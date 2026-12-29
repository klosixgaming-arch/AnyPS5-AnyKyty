#include "SamplerSpillProgram.hpp"
#include "ShaderRecompilerRun.hpp"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/passes/ReadLaneElimination.h"
#include "graphics/shader/recompiler/ir/passes/ShaderInfoCollection.h"
#include "spirv/unified1/GLSL.std.450.h"
#include "spirv/unified1/spirv.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

bool TestFixedLoopTail();
bool TestLoopGuardBarriers();

namespace {

struct Case {
	const char*           name;
	uint8_t               mode;
	uint8_t               shape;
	std::vector<uint32_t> words;
	bool                  requires_spirv = false;
	uint32_t              execution_mode = 0;
	bool                  quads_supported = true;
};

const std::vector<Case> Cases = {
    {"compute-image-lod-with-2x2-workgroup", 0x01, 0x05,
     {0xf1800000u, 0x00000000u, 0xe8040000u, 0x00000000u, 0xbf810000u}, true,
     spv::ExecutionModeDerivativeGroupQuadsKHR},
    {"compute-image-lod-with-4x2-workgroup", 0x01, 0x06,
     {0xf1800000u, 0x00000000u, 0xe8040000u, 0x00000000u, 0xbf810000u}, true,
     spv::ExecutionModeDerivativeGroupQuadsKHR},
    {"compute-image-lod-with-8x1-workgroup", 0x01, 0x03,
     {0xf1800000u, 0x00000000u, 0xe8040000u, 0x00000000u, 0xbf810000u}, true,
     spv::ExecutionModeDerivativeGroupLinearKHR},
    {"compute-image-lod-with-8x1-wave64-host32", 0x00, 0x03,
     {0xf1800000u, 0x00000000u, 0xe8040000u, 0x00000000u, 0xbf810000u}, true,
     spv::ExecutionModeDerivativeGroupQuadsKHR},
    {"compute-image-lod-with-2x2-without-quads-feature", 0x01, 0x05,
     {0xf1800000u, 0x00000000u, 0xe8040000u, 0x00000000u, 0xbf810000u}, true,
     spv::ExecutionModeDerivativeGroupLinearKHR, false},
    {"lds-append-in-a-vertex-shader", 0x03, 0x00, {0xd8f80000u, 0u, 0xbf810000u}, true},
    {"lds-consume-in-a-vertex-shader", 0x03, 0x00, {0xd8f40000u, 0u, 0xbf810000u}, true},
    {"lds-append-in-a-pixel-shader", 0x04, 0x00, {0xd8f80000u, 0u, 0xbf810000u}, true},
    {"lds-append-in-a-compute-shader", 0x02, 0x00, {0xd8f80000u, 0u, 0xbf810000u}, true},
    {"lds-consume-in-a-compute-shader", 0x02, 0x00, {0xd8f40000u, 0u, 0xbf810000u}, true},
    {"branch-target-outside-the-program", 0x00, 0x00, {0xbf827fffu, 0xbf810000u}},
    {"stale-lane-spill-after-read-lane-elimination", 0x32, 0x00, {0xd7610014u, 0x0201e205u, 0xbf810000u}},
    {"backward-branch-before-the-program", 0x00, 0x00, {0xbf828000u, 0xbf810000u}},
    {"setreg-float-mode-denorm", 0x00, 0x00, {0xb9801901u, 0xbf810000u}},
    {"empty-program-end", 0x00, 0x00, {0xbf810000u}},
    {"lds-atomic-in-a-pixel-shader", 0x04, 0x00, {0xd8000000u, 0x00000100u, 0xbf810000u}},
    {"lds-umin-in-a-vertex-shader", 0x03, 0x00, {0xd8070000u, 0x00000100u, 0xbf810000u}},
    {"image-get-lod-in-a-pixel-shader", 0x04, 0x00,
     {0xf1800108u, 0x00400400u, 0xf8000801u, 0x00000004u, 0xbf810000u}},
    {"image-gather-from-a-2d-image", 0x01, 0x00,
     {0xf35a218du, 0x7e000281u, 0x80000100u, 0xbf960001u, 0xbefe04c0u,
      0xea6f72eau, 0xbf8c0000u, 0xbf810000u}, true},
    {"null-export-in-a-compute-shader", 0x00, 0x00,
     {0xf8000891u, 0x03020100u, 0xbf810000u}},
    {"disabled-parameter-export-in-a-compute-shader", 0x00, 0x00,
     {0xf8000a00u, 0x03020100u, 0xbf810000u}},
};

bool BarrierDiagnostics() {
	struct Fixture {
		const char*           name;
		std::vector<uint32_t> words;
		uint8_t               mode            = 0x01u;
		uint8_t               shape           = 0x0fu;
		uint32_t              compute_local_x = 0u;
	};
	const std::array<Fixture, 7> fixtures {{
	    {"barrier-direct", {0xbf8a0000u, 0xbf810000u}},
	    {"barrier-partial-exec", {0xbe803c81u, 0xbf8a0000u, 0xbf810000u}},
	    {"barrier-reconverged-branch", {0x7e000501u, 0xbf068000u, 0xbf840001u, 0xbf800000u,
	                                     0xbf8a0000u, 0xbf810000u}},
	    {"barrier-wave-branch", {0x7e000501u, 0xbf068000u, 0xbf840001u, 0xbf8a0000u,
	                              0xbf810000u}},
	    {"barrier-one-wave32", {0xbf800000u, 0xbf800000u, 0x7e000501u, 0xbf068000u,
	                            0xbf840001u, 0xbf8a0000u, 0xbf810000u}, 0x01u, 0x0bu},
	    {"barrier-one-wave64", {0xbf800000u, 0xbf800000u, 0xbf800000u, 0x7e000501u,
	                            0xbf068000u, 0xbf840001u, 0xbf8a0000u, 0xbf810000u}, 0x00u, 0x0fu},
	    {"barrier-two-wave64", {0xbf800000u, 0xbf800000u, 0xbf800000u, 0xbf800000u,
	                            0x7e000501u, 0xbf068000u, 0xbf840001u, 0xbf8a0000u,
	                            0xbf810000u}, 0x00u, 0x0fu, 16u},
	}};

	std::FILE* capture = std::tmpfile();
	if (capture == nullptr) {
		std::printf("barrier-diagnostics: FAILED, cannot open diagnostic capture\n");
		return false;
	}
	const auto file_descriptor = [](std::FILE* stream) {
#if defined(_WIN32)
		return _fileno(stream);
#else
		return fileno(stream);
#endif
	};
	const auto duplicate = [](int descriptor) {
#if defined(_WIN32)
		return _dup(descriptor);
#else
		return dup(descriptor);
#endif
	};
	const auto redirect = [](int source, int destination) {
#if defined(_WIN32)
		return _dup2(source, destination);
#else
		return dup2(source, destination);
#endif
	};
	const auto close_descriptor = [](int descriptor) {
#if defined(_WIN32)
		return _close(descriptor);
#else
		return close(descriptor);
#endif
	};
	const int stderr_descriptor = file_descriptor(stderr);
	const int saved_descriptor = duplicate(stderr_descriptor);
	std::fflush(stderr);
	if (saved_descriptor < 0 || redirect(file_descriptor(capture), stderr_descriptor) < 0) {
		if (saved_descriptor >= 0) close_descriptor(saved_descriptor);
		std::fclose(capture);
		std::printf("barrier-diagnostics: FAILED, cannot redirect stderr\n");
		return false;
	}

	std::string failure;
	for (const auto& fixture: fixtures) {
		bool emitted = false;
		std::string refusal;
		KytyFuzz::Run(fixture.words, fixture.mode, fixture.shape, &refusal, &emitted,
		              nullptr, nullptr, fixture.compute_local_x);
		if (!emitted) {
			failure = std::string(fixture.name) + " did not emit SPIR-V: " + refusal;
			break;
		}
	}
	std::fflush(stderr);
	const bool restored = redirect(saved_descriptor, stderr_descriptor) >= 0;
	close_descriptor(saved_descriptor);
	if (!restored || std::fseek(capture, 0, SEEK_SET) != 0) {
		std::fclose(capture);
		std::printf("barrier-diagnostics: FAILED, cannot read diagnostic capture\n");
		return false;
	}
	std::string diagnostics;
	std::array<char, 4096> chunk {};
	for (size_t count = std::fread(chunk.data(), 1, chunk.size(), capture);
	     count != 0;
	     count = std::fread(chunk.data(), 1, chunk.size(), capture)) {
		diagnostics.append(chunk.data(), count);
	}
	std::fclose(capture);
	if (!failure.empty()) {
		std::printf("barrier-diagnostics: FAILED, %s\n", failure.c_str());
		return false;
	}
	constexpr std::string_view notice = "[HACK] possible divergent S_BARRIER: first at ";
	const auto first = diagnostics.find(notice);
	const auto second = first == std::string::npos ? std::string::npos : diagnostics.find(notice, first + notice.size());
	if (second == std::string::npos || diagnostics.find(notice, second + notice.size()) != std::string::npos) {
		std::printf("barrier-diagnostics: FAILED, expected exactly two divergent barrier notices: %s\n",
		            diagnostics.c_str());
		return false;
	}
	const auto first_line = diagnostics.substr(first, diagnostics.find('\n', first) - first);
	const auto second_line = diagnostics.substr(second, diagnostics.find('\n', second) - second);
	if (first_line.find("where=0xc") == std::string::npos ||
	    second_line.find("where=0x1c") == std::string::npos) {
		std::printf("barrier-diagnostics: FAILED, wrong barrier PCs: %s\n", diagnostics.c_str());
		return false;
	}
	return true;
}

struct Refusal {
	const char*           name;
	uint8_t               mode;
	uint8_t               shape;
	std::vector<uint32_t> words;
	const char*           reason;
	bool                  linear_supported = true;
	uint32_t              compute_local_x = 0u;
};

const std::vector<Refusal> Refusals = {
    {"compute-image-lod-with-1x1-workgroup", 0x01, 0x00,
     {0xf1800000u, 0x00000000u, 0xe8040000u, 0x00000000u, 0xbf810000u},
     "compute derivatives require four-lane workgroups"},
    {"compute-image-lod-with-3x1-workgroup", 0x01, 0x00,
     {0xf1800000u, 0x00000000u, 0xe8040000u, 0x00000000u, 0xbf810000u},
     "compute derivatives require four-lane workgroups", true, 3u},
    {"compute-image-lod-with-8x1-without-linear-feature", 0x01, 0x03,
     {0xf1800000u, 0x00000000u, 0xe8040000u, 0x00000000u, 0xbf810000u},
     "compute derivative group feature unavailable", false},
    {"vop3p-without-its-second-word", 0x3b, 0x07, {0x520a0001u, 0xce600001u}, "the code ends after"},
    {"literal-constant-without-its-word", 0x00, 0x00, {0x7e0002ffu}, "the code ends after"},
    {"vop1-dpp-without-its-modifier-word", 0x00, 0x00, {0x7e0002fau}, "the code ends after"},
    {"smem-without-its-second-word", 0x00, 0x00, {0xf4000000u}, "the code ends after"},
    {"mimg-nsa-without-its-address-words", 0x00, 0x00, {0xf0000002u, 0x00000000u}, "the code ends after"},
    {"position-export-from-a-pixel-shader", 0x04, 0x00, {0xf80008cfu, 0x03020100u, 0xbf810000u},
     "position export outside a vertex processing stage"},
    {"position-export-from-a-compute-shader", 0x00, 0x00, {0xf80008cfu, 0x03020100u, 0xbf810000u},
     "not valid in a compute shader"},
    {"parameter-export-from-a-compute-shader", 0x00, 0x00,
     {0xf8000a01u, 0x03020100u, 0xbf810000u},
     "not valid in a compute shader"},
    {"depth-compare-sample-on-a-3d-image", 0x04, 0x00, {0xf0a00110u, 0x00400400u, 0xf8000801u, 0x00000004u, 0xbf810000u},
     "depth comparison with a 3D image"},
    {"image-gather-from-a-3d-image", 0x01, 0x00,
     {0xf35a2195u, 0x7e000281u, 0x80000100u, 0xbf960001u, 0xbefe04c0u,
      0xea6f72eau, 0xbf8c0000u, 0xbf810000u}, "gathers from a 3D image"},
    {"depth-compare-sample-on-a-multisampled-image", 0x04, 0x00, {0xf0a00130u, 0x00400400u, 0xf8000801u, 0x00000004u, 0xbf810000u},
     "samples a multisampled image"},
    {"sample-on-a-multisampled-image", 0x04, 0x00, {0xf0800130u, 0x00400400u, 0xf8000801u, 0x00000004u, 0xbf810000u},
     "samples a multisampled image"},
    {"image-get-lod-in-a-vertex-shader", 0x03, 0x00,
     {0xf1800308u, 0x00820000u, 0xf80008cfu, 0x03020100u, 0xbf810000u},
     "image_get_lod requires a pixel or compute shader"},
};

struct MinLodCase {
	const char*           name;
	std::vector<uint32_t> words;
	bool                  clamped;
};

const std::vector<MinLodCase> MinLodCases = {
    {"image-sample", {0xf0800108u, 0x00400400u, 0xf8000801u, 0x00000004u, 0xbf810000u}, false},
    {"image-sample-cl", {0xf0840108u, 0x00400400u, 0xf8000801u, 0x00000004u, 0xbf810000u}, true},
    {"image-sample-b-cl", {0xf0980108u, 0x00400400u, 0xf8000801u, 0x00000004u, 0xbf810000u}, true},
    {"image-sample-d-cl", {0xf08c0108u, 0x00400400u, 0xf8000801u, 0x00000004u, 0xbf810000u}, true},
};

bool HasMinLodCapability(std::span<const uint32_t> words) {
	for (size_t offset = 5; offset < words.size();) {
		const uint32_t count = words[offset] >> 16u;
		if (count == 0u || count > words.size() - offset) return false;
		if ((words[offset] & 0xffffu) == spv::OpCapability && count == 2u &&
		    words[offset + 1u] == spv::CapabilityMinLod) return true;
		offset += count;
	}
	return false;
}

bool NormalizedFormatExactSpirv() {
	for (const uint32_t format: {1u, 2u, 7u, 8u}) {
		const uint32_t load = 0xe8001000u | ((format & 0xfu) << 19u) | ((format >> 4u) << 23u);
		const std::vector<uint32_t> code = {0x34020084u, load, 0x80000201u, 0xbf8c0000u,
		                                    0xe0701000u, 0x80010201u, 0xbf810000u};
		std::string refusal;
		bool emitted = false;
		std::vector<uint32_t> spirv;
		KytyFuzz::Run(code, 0x02, 0x00, &refusal, &emitted, nullptr, &spirv);
		std::string validation;
		if (!emitted || !KytyFuzz::Valid(spirv, validation)) {
			std::printf("normalized-format-exact-spirv: FAILED format %u: %s %s\n",
			            format, refusal.c_str(), validation.c_str());
			return false;
		}
		bool found_msb = false;
		for (size_t offset = 5u; offset < spirv.size();) {
			const uint32_t count = spirv[offset] >> 16u;
			if (count == 0u || count > spirv.size() - offset) return false;
			const auto opcode = static_cast<spv::Op>(spirv[offset] & 0xffffu);
			if (opcode == spv::OpFDiv) {
				std::printf("normalized-format-exact-spirv: FAILED format %u contains OpFDiv\n", format);
				return false;
			}
			if (opcode == spv::OpExtInst && count >= 5u && spirv[offset + 4u] == GLSLstd450FindUMsb) {
				found_msb = true;
			}
			offset += count;
		}
		if (!found_msb) {
			std::printf("normalized-format-exact-spirv: FAILED format %u has no integer normalization\n", format);
			return false;
		}
	}
	return true;
}

bool MinLodFeature() {
	for (const auto& entry: MinLodCases) {
		for (const bool native: {true, false}) {
			auto profile = KytyFuzz::Profile();
			profile.shader_resource_min_lod = native;
			std::vector<uint32_t> spirv;
			std::string           refusal;
			bool                  emitted = false;
			KytyFuzz::Run(entry.words, 0x04, 0x00, &refusal, &emitted, &profile, &spirv);
			if (entry.clamped && !native) {
				if (!emitted && refusal.find("requires shaderResourceMinLod") != std::string::npos) continue;
			} else {
				std::string message;
				if (emitted && KytyFuzz::Valid(spirv, message) &&
				    HasMinLodCapability(spirv) == entry.clamped) continue;
			}
			std::printf("min-lod-feature: FAILED, %s, shaderResourceMinLod=%d: %s\n",
			            entry.name, native, refusal.c_str());
			return false;
		}
	}
	return true;
}

struct ModeWrite {
	uint32_t word;
	uint32_t bits;
};

const std::vector<ModeWrite> ModeWrites = {
    {0xb9801801u, 0x0fu},
    {0xb9801901u, 0xf0u},
    {0xb980f801u, 0xffu},
    {0xb9801881u, 0x3cu},
    {0xb9800201u, 0x00u},
    {0xb9801803u, 0x00u},
    {0xb9001801u, 0x00u},
};

bool HasExecutionMode(const std::vector<uint32_t>& words, uint32_t expected) {
	for (size_t offset = 5; offset < words.size();) {
		const uint32_t count = words[offset] >> 16u;
		if (count == 0u || count > words.size() - offset) return false;
		if ((words[offset] & 0xffffu) == spv::OpExecutionMode && count >= 3u &&
		    words[offset + 2u] == expected) {
			return true;
		}
		offset += count;
	}
	return false;
}

bool F32CompareFlushSkipsNormalImmediate() {
	namespace Gfx        = KytyFuzz::Gfx;
	namespace Recompiler = KytyFuzz::Recompiler;
	namespace IR         = KytyFuzz::IR;
	struct Variant {
		const char*     name;
		IR::ValueOpcode op;
		bool            lhs_imm;
		uint32_t        lhs_bits;
		bool            rhs_imm;
		uint32_t        rhs_bits;
		bool            flush;
		size_t          expected_flushes;
		size_t          expected_selects;
	};
	const std::array<Variant, 11> variants {{
	    {"dyn_vs_one", IR::ValueOpcode::FPOrdLessThan32, false, 0u, true, 0x3f800000u, true, 0u, 1u},
	    {"dyn_vs_zero", IR::ValueOpcode::FPOrdLessThan32, false, 0u, true, 0x00000000u, true, 0u, 1u},
	    {"zero_vs_dyn", IR::ValueOpcode::FPOrdLessThan32, true, 0x00000000u, false, 0u, true, 0u, 1u},
	    {"dyn_vs_dyn", IR::ValueOpcode::FPOrdLessThan32, false, 0u, false, 0u, true, 2u, 3u},
	    {"dyn_vs_pos_denorm", IR::ValueOpcode::FPOrdLessThan32, false, 0u, true, 0x00400000u, true, 0u, 1u},
	    {"dyn_vs_flt_min", IR::ValueOpcode::FPOrdLessThan32, false, 0u, true, 0x00800000u, true, 0u, 1u},
	    {"dyn_vs_neg_denorm", IR::ValueOpcode::FPOrdLessThan32, false, 0u, true, 0x80400000u, true, 0u, 1u},
	    {"dyn_vs_dyn_no_flush", IR::ValueOpcode::FPOrdLessThan32, false, 0u, false, 0u, false, 0u, 1u},
	    {"one_vs_dyn", IR::ValueOpcode::FPOrdLessThan32, true, 0x3f800000u, false, 0u, true, 0u, 1u},
	    {"dyn_eq_zero", IR::ValueOpcode::FPOrdEqual32, false, 0u, true, 0x00000000u, true, 1u, 1u},
	    {"dyn_eq_pos_denorm", IR::ValueOpcode::FPOrdEqual32, false, 0u, true, 0x00400000u, true, 1u, 1u},
	}};
	for (const auto& v: variants) {
		IR::Program program;
		program.stage     = Gfx::ShaderType::Pixel;
		program.wave_size = 64u;
		program.block_storage.push_back(std::make_unique<IR::Block>());
		auto& block = *program.block_storage.back();
		program.blocks.push_back(&block);
		block.terminator.kind = Recompiler::CFG::TerminatorKind::Return;

		auto make_arg = [&](bool is_imm, uint32_t bits, uint32_t comp) -> IR::Value {
			if (is_imm) {
				return IR::Value::F32(std::bit_cast<float>(bits));
			}
			auto& raw_val = block.AppendNewInst(
			    IR::ValueOpcode::GetBuiltin,
			    {IR::Value(static_cast<uint32_t>(IR::StageInputKind::FragCoord)), IR::Value(comp)});
			return IR::Value(&block.AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&raw_val)}));
		};
		const auto lhs = make_arg(v.lhs_imm, v.lhs_bits, 0u);
		const auto rhs = make_arg(v.rhs_imm, v.rhs_bits, 1u);
		IR::FPCompareFlags flags {};
		flags.flush_input_denorms = v.flush;
		auto& cmp = block.AppendNewInst(v.op, {lhs, rhs});
		cmp.SetFlags(flags);
		auto& sel = block.AppendNewInst(IR::ValueOpcode::SelectU32,
		                                {IR::Value(&cmp), IR::Value(0x3f800000u), IR::Value(0u)});
		auto& out = block.AppendNewInst(
		    IR::ValueOpcode::CompositeConstructU32x4,
		    {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0x3f800000u)});
		program.export_info.push_back({IR::ExportTargetKind::Mrt, 0u, 0xfu, false, false});
		block.AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out), IR::Value(true)},
		                    std::bit_cast<uint64_t>(IR::ExportFlags {.index = 0u}));

		Gfx::ShaderPixelInputInfo pixel {};
		pixel.wave_size             = 64u;
		pixel.target_shader_mask    = 0xfu;
		pixel.target_output_mode[0] = 9u;
		pixel.target_export_mapping.fill({});
		program.srt_plan_complete          = true;
		program.resource_tracking_complete = true;
		IR::CollectShaderInfo(program, {.pixel = &pixel});
		const Recompiler::Spirv::Profile profile {};
		const auto spirv = Recompiler::Spirv::EmitProgram(program, {.pixel = &pixel},
		                                                  IR::PushData::PixelStart, profile);
		std::string validation;
		if (!KytyFuzz::Valid(spirv, validation)) {
			std::printf("float-mode-bits: FAILED %s invalid SPIR-V: %s\n", v.name, validation.c_str());
			return false;
		}
		size_t fabs_count   = 0u;
		size_t select_count = 0u;
		std::set<uint32_t> fabs_operands;
		for (size_t offset = 5u; offset < spirv.size();) {
			const uint32_t count = spirv[offset] >> 16u;
			if (count == 0u || count > spirv.size() - offset) return false;
			const auto opcode = static_cast<spv::Op>(spirv[offset] & 0xffffu);
			if (opcode == spv::OpExtInst && count == 6u && spirv[offset + 4u] == GLSLstd450FAbs) {
				fabs_operands.insert(spirv[offset + 5u]);
				fabs_count++;
			} else if (opcode == spv::OpSelect) {
				select_count++;
			}
			offset += count;
		}
		if (fabs_count != v.expected_flushes || fabs_operands.size() != fabs_count ||
		    select_count != v.expected_selects) {
			std::printf("float-mode-bits: FAILED %s expected %zu FAbs / %zu Select, got %zu (unique %zu) / %zu\n",
			            v.name, v.expected_flushes, v.expected_selects, fabs_count, fabs_operands.size(),
			            select_count);
			return false;
		}
	}
	return true;
}

bool FloatModeBits() {
	namespace Decoder = Libs::Graphics::ShaderRecompiler::Decoder;
	bool ok = true;
	for (const auto& write: ModeWrites) {
		const std::vector<uint32_t> code = {write.word};
		Decoder::Instruction        inst;
		Decoder::DecodeInstruction(code, 0, inst);
		const auto bits = Decoder::FloatModeBitsWritten(inst);
		if (bits != write.bits) {
			std::printf("float-mode-bits: FAILED 0x%08x gives 0x%02x, expected 0x%02x\n", write.word, bits, write.bits);
			ok = false;
		}
	}
	if (!F32CompareFlushSkipsNormalImmediate()) ok = false;
	return ok;
}


bool PortedOpcodes() {
	const auto validate = [](const char* name, std::vector<uint32_t> code, uint8_t mode) {
		code.push_back(0xbf810000u);
		std::string refusal;
		std::vector<uint32_t> spirv;
		bool emitted = false;
		KytyFuzz::Run(code, mode, 0, &refusal, &emitted, nullptr, &spirv);
		if (!emitted || !KytyFuzz::Valid(spirv, refusal)) {
			std::printf("ported-opcodes: FAILED %s: %s\n", name, refusal.c_str());
			return false;
		}
		return true;
	};

	std::vector<uint32_t> scalar {
	    0xbe800381u, 0xbf068181u, 0xbe800582u, 0xb100fffdu,
	    0xbe8203ffu, 0x80000000u, 0xbe830380u, 0x9504ff02u, 0x0001001fu};
	for (const auto opcode : {0x25u, 0x26u, 0x27u, 0x29u, 0x2au, 0x2bu, 0x38u,
	                          0x3du, 0x3eu, 0x3fu, 0x41u, 0x42u, 0x43u, 0x45u}) {
		scalar.push_back(0xbe860000u | (opcode << 8u) | 2u);
	}
	if (!validate("scalar ALU", std::move(scalar), 0x00)) return false;

	std::vector<uint32_t> compare {0xbe86047eu, 0x7e000281u, 0x7e020282u};
	for (const auto opcode : {0x10u, 0x1fu, 0x90u, 0x97u, 0xbbu, 0xbeu, 0xd0u, 0xd7u}) {
		compare.push_back(0xbefe0406u);
		compare.push_back(0x7c000200u | (opcode << 17u) | 256u);
	}
	if (!validate("vector compare and EXEC", std::move(compare), 0x01)) return false;

	std::vector<uint32_t> sdwa {0x7e000281u, 0x7e020282u, 0x7e040283u, 0x7e060284u};
	for (const auto opcode : {0x12u, 0x13u, 0x14u, 0x3bu}) {
		sdwa.push_back(0x7e0800f9u | (opcode << 9u));
		sdwa.push_back(0x00050600u);
	}
	for (const auto opcode : {0x05u, 0x0fu, 0x10u, 0x29u, 0x2au}) {
		sdwa.push_back((opcode << 25u) | 0x000802f9u);
		sdwa.push_back(opcode < 0x29u ? 0x06061600u : 0x04041400u);
	}
	return validate("SDWA", std::move(sdwa), 0x01);
}

struct OffsetCase {
	uint32_t segment;
	uint32_t offset;
	uint32_t expected;
};

const std::vector<OffsetCase> OffsetCases = {
    {0u, 0x7ffu, 0x000007ffu},
    {0u, 0x800u, 0x00000000u},
    {0u, 0xfffu, 0x000007ffu},
    {1u, 0x7ffu, 0x000007ffu},
    {1u, 0x800u, 0xfffff800u},
    {1u, 0xfffu, 0xffffffffu},
};

bool FlatOffsets() {
	namespace Decoder = Libs::Graphics::ShaderRecompiler::Decoder;
	bool ok = true;
	for (const auto& entry: OffsetCases) {
		const std::vector<uint32_t> code = {
		    (0x37u << 26u) | (entry.segment << 14u) | (0x0cu << 18u) | entry.offset,
		    (0x7fu << 16u),
		};
		Decoder::Instruction inst;
		Decoder::DecodeInstruction(code, 0, inst);
		if (inst.offset != entry.expected || inst.memory_segment != entry.segment) {
			std::printf("flat-offsets: FAILED segment %u offset 0x%03x gives 0x%08x/segment %u, expected 0x%08x/segment %u\n",
			            entry.segment, entry.offset, inst.offset, inst.memory_segment, entry.expected, entry.segment);
			ok = false;
		}
	}
	return ok;
}

bool SamplerSpillPhi() {
	const auto& shader = SamplerSpillProgram::Words;
	auto runtime_branch = shader;
	runtime_branch[SamplerSpillProgram::RestoreCompare] = 0xbf068002u;
	std::string refusal;
	KytyFuzz::Run(runtime_branch, 1, 0, &refusal, nullptr, nullptr, nullptr, 32u);
	if (refusal.find("GetSamplerResource dword 0 is not a valid runtime value") == std::string::npos) {
		std::printf("sampler-spill-phi: FAILED, unexpected result on the reachable reuse path: %s\n", refusal.c_str());
		return false;
	}

	auto unconditional_restore = shader;
	unconditional_restore[SamplerSpillProgram::RestoreBranch] = 0xbf800000u;
	const decltype(unconditional_restore)* cases[] {&unconditional_restore, &shader};
	for (const auto* code: cases) {
		bool emitted = false;
		std::vector<uint32_t> spirv;
		refusal.clear();
		KytyFuzz::Run(*code, 1, 0, &refusal, &emitted, nullptr, &spirv, 32u);
		if (!emitted || !KytyFuzz::Valid(spirv, refusal)) {
			std::printf("sampler-spill-phi: FAILED, %s restore: %s\n",
			            code == &shader ? "guarded" : "unconditional", refusal.c_str());
			return false;
		}
	}
	return true;
}

std::string ImageSpillSources(std::span<const uint32_t> code, uint32_t wave) {
	namespace IR = KytyFuzz::IR;
	try {
		Common::SoftExitScope soft;
		static const auto profile = KytyFuzz::Profile();
		const std::vector<uint32_t> user_data(16u, 0u);
		KytyFuzz::Gfx::ShaderComputeInputInfo compute {};
		compute.wave_size          = wave;
		compute.host_subgroup_size = 32;
		compute.threads_num[0]     = wave;
		compute.threads_num[1]     = 1;
		compute.threads_num[2]     = 1;
		compute.thread_ids_num     = 2;
		compute.group_id[0] = compute.group_id[1] = compute.group_id[2] = true;
		compute.workgroup_register = 16;
		KytyFuzz::Recompiler::CompileOptions options;
		options.stage              = KytyFuzz::ShaderType::Compute;
		options.wave_size          = wave;
		options.shader_hash        = 0x1234567812345678ull;
		options.dump_ir            = false;
		options.emit_debug_info    = false;
		options.native_ray_tracing = true;
		options.profile            = &profile;
		options.user_data          = user_data;
		options.input_info.compute = &compute;
		const auto source     = KytyFuzz::Recompiler::PrepareShaderSource(code, options);
		auto       translated = KytyFuzz::Recompiler::TranslateProgram(source.decoded, options);
		const auto plan       = IR::ExtractResourcePlan(translated.program);
		if (plan.info.images.size() != 1u) return "the shader does not plan one image";
		const auto& descriptor = plan.descriptor_sources.at(plan.info.images[0].source);
		if (descriptor.dword_count != 8u) return "the image descriptor does not have 8 dwords";
		for (uint32_t dword = 0; dword < 8u; dword++) {
			const auto* read = descriptor.dwords[dword].Resolve().TryInstruction();
			if (read == nullptr || read->GetOpcode() != IR::ValueOpcode::LoadAddressU32) {
				return "image descriptor dword " + std::to_string(dword) + " is not a load";
			}
			const auto& memory = plan.memory_info.at(read->Flags<IR::MemoryFlags>().index);
			if (memory.component_index != dword || memory.offset != 0x40u + 4u * dword) {
				return "image descriptor dword " + std::to_string(dword) + " is not dword " +
				       std::to_string(dword) + " of the descriptor load";
			}
		}
		return {};
	} catch (const std::exception& error) {
		return error.what();
	}
}

bool ImageSpillOtherLane() {
	constexpr std::array<uint32_t, 18> shader {
	    0xf40c0401u, 0xfa000040u, 0xbf8cc07fu, 0xbf0d8006u, 0xbf850009u, 0xd7610028u,
	    0x00010a10u, 0xbf820007u, 0xd7610028u, 0x0001127eu, 0xd7600010u, 0x00010b28u,
	    0xf0200108u, 0x00040010u, 0xbf810000u, 0xbf0d8106u, 0xbf85fff7u, 0xbf810000u,
	};
	for (const uint32_t wave: {32u, 64u}) {
		bool emitted = false;
		std::vector<uint32_t> spirv;
		std::string refusal;
		KytyFuzz::Run(shader, wave == 32u ? 1 : 0, 0, &refusal, &emitted, nullptr, &spirv, wave);
		if (!emitted || !KytyFuzz::Valid(spirv, refusal)) {
			std::printf("image-spill-other-lane: FAILED, wave%u: %s\n", wave, refusal.c_str());
			return false;
		}
		if (const auto problem = ImageSpillSources(shader, wave); !problem.empty()) {
			std::printf("image-spill-other-lane: FAILED, wave%u: %s\n", wave, problem.c_str());
			return false;
		}
	}
	auto unspilled_path = shader;
	unspilled_path[4] = 0xbf850003u;
	std::string refusal;
	KytyFuzz::Run(unspilled_path, 1, 0, &refusal, nullptr, nullptr, nullptr, 32u);
	if (refusal.find("GetImageResource dword 0 is not a valid runtime value") == std::string::npos) {
		std::printf("image-spill-other-lane: FAILED, a path to the reload without the spill: %s\n", refusal.c_str());
		return false;
	}
	return true;
}

bool PhiReachability() {
	using namespace KytyFuzz::IR;
	using Term = KytyFuzz::Recompiler::CFG::TerminatorKind;
	enum class Input { Same, Conflict, Undef, Runtime, Unreachable, Unseeded };
	for (const auto input: {Input::Same, Input::Conflict, Input::Undef, Input::Runtime, Input::Unreachable,
	                        Input::Unseeded}) {
		Program program;
		program.user_data_count = 1;
		for (uint32_t id = 0; id < 8; ++id) {
			auto& block = *program.block_storage.emplace_back(std::make_unique<Block>());
			block.id = id;
			program.blocks.push_back(&block);
		}
		auto& entry       = *program.blocks[0];
		auto& outer       = *program.blocks[1];
		auto& inner       = *program.blocks[2];
		auto& keep        = *program.blocks[3];
		auto& update      = *program.blocks[4];
		auto& inner_latch = *program.blocks[5];
		auto& outer_latch = *program.blocks[6];
		auto& exit        = *program.blocks[7];
		const auto link = [](Block& from, Block& yes, Block* no = nullptr, Value condition = {}) {
			from.terminator.kind        = no == nullptr ? Term::Branch : Term::ConditionalBranch;
			from.terminator.true_block  = &yes;
			from.terminator.false_block = no;
			from.condition             = condition;
			from.AddBranch(&yes);
			if (no != nullptr) from.AddBranch(no);
		};
		const Value runtime(&entry.AppendNewInst(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(0u))}));
		const Value predicate(&entry.AppendNewInst(ValueOpcode::INotEqual32, {runtime, Value(0u)}));
		const auto phi_flags = static_cast<uint64_t>(Type::U32);
		auto& carried_outer = outer.AppendNewInst(ValueOpcode::Phi, {}, phi_flags);
		auto& outer_count   = outer.AppendNewInst(ValueOpcode::Phi, {}, phi_flags);
		auto& carried_inner = inner.AppendNewInst(ValueOpcode::Phi, {}, phi_flags);
		auto& inner_count   = inner.AppendNewInst(ValueOpcode::Phi, {}, phi_flags);
		auto& joined        = inner_latch.AppendNewInst(ValueOpcode::Phi, {}, phi_flags);
		constexpr auto exec_nonzero = KytyFuzz::Recompiler::CFG::BranchCondition::ExecNonZero;
		const auto exec = input == Input::Unreachable ? Value(true) : predicate;
		const Value condition(&inner.AppendNewInst(ValueOpcode::ConditionRef, {exec}, static_cast<uint64_t>(exec_nonzero)));
		link(entry, outer);
		link(outer, inner);
		link(inner, keep, &update, condition);
		link(keep, inner_latch);
		link(update, inner_latch);
		const auto repeat = [&](Block& first, Block& header, Block& latch, Block& end, Inst& count) {
			const Value next(&latch.AppendNewInst(ValueOpcode::IAdd32, {Value(&count), Value(1u)}));
			const Value more(&latch.AppendNewInst(ValueOpcode::INotEqual32, {next, Value(2u)}));
			link(latch, header, &end, more);
			count.AddPhiOperand(&first, Value(0u));
			count.AddPhiOperand(&latch, next);
		};
		repeat(outer, inner, inner_latch, outer_latch, inner_count);
		repeat(entry, outer, outer_latch, exit, outer_count);
		Value next(17u);
		switch (input) {
			case Input::Undef: next = Value(&update.AppendNewInst(ValueOpcode::UndefU32)); break;
			case Input::Runtime:
			case Input::Unseeded: next = runtime; break;
			case Input::Conflict:
			case Input::Unreachable: next = Value(29u); break;
			case Input::Same: break;
		}
		const auto seed = input == Input::Unseeded ? Value(&entry.AppendNewInst(ValueOpcode::UndefU32)) : Value(17u);
		carried_outer.AddPhiOperand(&entry, seed);
		carried_outer.AddPhiOperand(&outer_latch, Value(&joined));
		carried_inner.AddPhiOperand(&outer, Value(&carried_outer));
		carried_inner.AddPhiOperand(&inner_latch, Value(&joined));
		joined.AddPhiOperand(&keep, Value(&carried_inner));
		joined.AddPhiOperand(&update, next);
		auto& increment = exit.AppendNewInst(ValueOpcode::IAdd32, {Value(&joined), Value(1u)});
		auto& output = exit.AppendNewInst(ValueOpcode::ReferenceU32, {Value(&increment)});
		ValidateProgram(program);
		ConstantPropagationPass(program.blocks);
		RemoveIdentities(program);
		ValidateProgram(program);
		const bool fold = input == Input::Same || input == Input::Unreachable;
		const auto* add = output.Arg(0).TryInstruction();
		const auto* phi = add != nullptr && add->GetOpcode() == ValueOpcode::IAdd32
		                      ? add->Arg(0).TryInstruction() : nullptr;
		if (fold ? output.Arg(0) != Value(18u)
		         : phi == nullptr || phi->GetOpcode() != ValueOpcode::Phi || phi->Arg(1) != next) {
			std::printf("phi-reachability: FAILED for nested loop input %u\n", static_cast<unsigned>(input));
			return false;
		}
	}

	return true;
}

struct MadCase {
	const char*           name;
	std::vector<uint32_t> words;
	bool                  fused;
};

const std::vector<MadCase> MadCases = {
    {"v_mac_f32", {0x7e080302u, 0x3e080300u, 0xf8000801u, 0x00000004u, 0xbf810000u}, false},
    {"v_mad_f32", {0xd5410004u, 0x040a0300u, 0xf8000801u, 0x00000004u, 0xbf810000u}, false},
    {"v_fmac_f32", {0x7e080302u, 0x56080300u, 0xf8000801u, 0x00000004u, 0xbf810000u}, true},
    {"v_fma_f32", {0xd54b0004u, 0x040a0300u, 0xf8000801u, 0x00000004u, 0xbf810000u}, true},
};

struct MadScan {
	uint32_t fma            = 0;
	uint32_t product_sums   = 0;
	uint32_t exact_products = 0;
	uint32_t output_stores  = 0;
	uint32_t output_type    = 0;
	uint32_t f32_type       = 0;
	size_t   output_store   = 0;
	size_t   first_function = 0;
};

MadScan ScanMad(const std::vector<uint32_t>& words) {
	MadScan                    scan;
	std::set<uint32_t>         glsl;
	std::set<uint32_t>         f32_types;
	std::set<uint32_t>         no_contraction;
	std::set<uint32_t>         location_zero;
	std::set<uint32_t>         output_variables;
	std::map<uint32_t, uint32_t> vector_sizes;
	std::map<uint32_t, size_t> definitions;
	std::vector<size_t>       stores;
	for (size_t offset = 5; offset < words.size();) {
		const uint32_t count = words[offset] >> 16u;
		if (count == 0u || count > words.size() - offset) return {};
		const auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
		if (opcode == spv::OpExtInstImport && count >= 3u &&
		    std::string_view(reinterpret_cast<const char*>(&words[offset + 2u])).starts_with("GLSL.std.450")) {
			glsl.insert(words[offset + 1u]);
		}
		if (opcode == spv::OpTypeFloat && count >= 3u && words[offset + 2u] == 32u) {
			f32_types.insert(words[offset + 1u]);
			scan.f32_type = words[offset + 1u];
		}
		if (opcode == spv::OpTypeVector && count >= 4u) vector_sizes.emplace(words[offset + 1u], words[offset + 3u]);
		if (opcode == spv::OpDecorate && count >= 3u) {
			if (words[offset + 2u] == spv::DecorationNoContraction) no_contraction.insert(words[offset + 1u]);
			if (count >= 4u && words[offset + 2u] == spv::DecorationLocation && words[offset + 3u] == 0u) {
				location_zero.insert(words[offset + 1u]);
			}
		}
		if (opcode == spv::OpVariable && count >= 4u && words[offset + 3u] == spv::StorageClassOutput) {
			output_variables.insert(words[offset + 2u]);
		}
		if (opcode == spv::OpStore && count >= 3u) stores.push_back(offset);
		if (opcode == spv::OpFunction && scan.first_function == 0u) scan.first_function = offset;
		if (count >= 3u) {
			switch (opcode) {
				case spv::OpBitcast:
				case spv::OpCopyObject:
				case spv::OpCompositeConstruct:
				case spv::OpCompositeExtract:
				case spv::OpCompositeInsert:
				case spv::OpVectorShuffle:
				case spv::OpVectorExtractDynamic:
				case spv::OpFNegate:
				case spv::OpFAdd:
				case spv::OpFMul:
				case spv::OpExtInst:
				case spv::OpLoad:
				case spv::OpConstantComposite:
				case spv::OpConstantNull:
					definitions.emplace(words[offset + 2u], offset);
					break;
				default: break;
			}
		}
		offset += count;
	}
	uint32_t output = 0u;
	for (const auto variable: output_variables) {
		if (!location_zero.contains(variable)) continue;
		if (output != 0u) return {};
		output = variable;
	}
	if (output == 0u) return scan;
	for (const auto store: stores) {
		if (words[store + 1u] != output) continue;
		++scan.output_stores;
		scan.output_store = store;
	}
	if (scan.output_stores != 1u) return scan;
	const auto root = words[scan.output_store + 2u];
	if (const auto found = definitions.find(root); found != definitions.end()) {
		scan.output_type = words[found->second + 1u];
	}
	std::vector<std::pair<uint32_t, uint32_t>> pending {{root, 0u}};
	std::set<std::pair<uint32_t, uint32_t>>    visited;
	while (!pending.empty()) {
		const auto [id, lane] = pending.back();
		pending.pop_back();
		if (!visited.insert({id, lane}).second) continue;
		const auto found = definitions.find(id);
		if (found == definitions.end()) continue;
		const auto offset = found->second;
		const auto count = words[offset] >> 16u;
		const auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
		if (lane == UINT32_MAX && opcode == spv::OpExtInst && count >= 8u && f32_types.contains(words[offset + 1u]) &&
		    glsl.contains(words[offset + 3u]) && words[offset + 4u] == 50u) {
			++scan.fma;
		}
		if (lane == UINT32_MAX && opcode == spv::OpFAdd && count >= 5u &&
		    f32_types.contains(words[offset + 1u])) {
			for (const auto operand: {words[offset + 3u], words[offset + 4u]}) {
				const auto product = definitions.find(operand);
				if (product == definitions.end()) continue;
				const auto product_offset = product->second;
				if ((words[product_offset] & 0xffffu) != spv::OpFMul ||
				    !f32_types.contains(words[product_offset + 1u])) continue;
				++scan.product_sums;
				scan.exact_products += no_contraction.contains(operand) && no_contraction.contains(id);
			}
		}
		const auto push = [&](size_t index, uint32_t component) {
			if (index < count) pending.emplace_back(words[offset + index], component);
		};
		switch (opcode) {
			case spv::OpBitcast:
			case spv::OpCopyObject:
			case spv::OpFNegate: push(3u, lane); break;
			case spv::OpCompositeConstruct:
				if (lane != UINT32_MAX) push(3u + lane, UINT32_MAX);
				break;
			case spv::OpCompositeExtract:
				if (lane == UINT32_MAX && count == 5u) push(3u, words[offset + 4u]);
				break;
			case spv::OpCompositeInsert:
				if (lane != UINT32_MAX && count == 6u) {
					if (words[offset + 5u] == lane) push(3u, UINT32_MAX);
					else push(4u, lane);
				}
				break;
			case spv::OpVectorShuffle:
				if (lane != UINT32_MAX && 5u + lane < count) {
					const auto first = definitions.find(words[offset + 3u]);
					if (first == definitions.end()) break;
					const auto size = vector_sizes.find(words[first->second + 1u]);
					if (size == vector_sizes.end()) break;
					const auto selected = words[offset + 5u + lane];
					if (selected < size->second) push(3u, selected);
					else if (selected != UINT32_MAX) push(4u, selected - size->second);
				}
				break;
			case spv::OpVectorExtractDynamic:
				if (lane == UINT32_MAX && count >= 5u) {
					const auto vec = definitions.find(words[offset + 3u]);
					if (vec != definitions.end()) {
						const auto size = vector_sizes.find(words[vec->second + 1u]);
						const uint32_t components = size != vector_sizes.end() ? size->second : 4u;
						for (uint32_t c = 0; c < components; ++c) push(3u, c);
					}
				}
				break;
			case spv::OpFAdd:
			case spv::OpFMul:
				push(3u, lane);
				push(4u, lane);
				break;
			case spv::OpExtInst:
				for (size_t index = 5u; index < count; ++index) push(index, lane);
				break;
			default: break;
		}
	}
	return scan;
}

std::vector<uint32_t> MaskMadOutput(const std::vector<uint32_t>& words, const MadScan& scan) {
	if (scan.output_stores != 1u || scan.output_type == 0u || scan.first_function == 0u) return {};
	auto masked = words;
	const auto replacement = masked[3u]++;
	masked[scan.output_store + 2u] = replacement;
	masked.insert(masked.begin() + scan.first_function,
	              {(3u << 16u) | static_cast<uint32_t>(spv::OpUndef), scan.output_type, replacement});
	return masked;
}

std::vector<uint32_t> MaskMadComponent(const std::vector<uint32_t>& words, const MadScan& scan) {
	if (scan.output_stores != 1u || scan.output_type == 0u || scan.f32_type == 0u ||
	    scan.first_function == 0u || scan.first_function >= scan.output_store) return {};
	auto masked = words;
	const auto source = masked[scan.output_store + 2u];
	const auto undefined = masked[3u]++;
	const auto replacement = masked[3u]++;
	masked[scan.output_store + 2u] = replacement;
	masked.insert(masked.begin() + scan.first_function,
	              {(3u << 16u) | static_cast<uint32_t>(spv::OpUndef), scan.f32_type, undefined});
	masked.insert(masked.begin() + scan.output_store + 3u,
	              {(6u << 16u) | static_cast<uint32_t>(spv::OpCompositeInsert),
	               scan.output_type, replacement, undefined, source, 0u});
	return masked;
}

bool MadNotFused() {
	bool ok = true;
	for (const auto& entry: MadCases) {
		for (const bool exact: {true, false}) {
			const std::string what = std::string(entry.name) + (exact ? "" : " with f32_product_no_contraction off");
			auto profile = KytyFuzz::Profile();
			profile.f32_product_no_contraction = exact;
			std::vector<uint32_t> spirv;
			std::string           refusal;
			bool                  emitted = false;
			KytyFuzz::Run(entry.words, 0x04, 0x00, &refusal, &emitted, &profile, &spirv);
			if (!emitted) {
				std::printf("mad-not-fused: FAILED, %s did not emit SPIR-V: %s\n", what.c_str(), refusal.c_str());
				ok = false;
				continue;
			}
			std::string message;
			if (!KytyFuzz::Valid(spirv, message)) {
				std::printf("mad-not-fused: FAILED, %s is not valid SPIR-V: %s\n", what.c_str(), message.c_str());
				ok = false;
				continue;
			}
			const auto scan     = ScanMad(spirv);
			const bool expected = scan.output_stores == 1u &&
			                      (entry.fused ? scan.fma == 1u && scan.product_sums == 0u
			                                   : scan.fma == 0u && scan.product_sums == 1u && scan.exact_products == 1u);
			if (!expected) {
				std::printf("mad-not-fused: FAILED, %s: fma=%u product_sums=%u no_contraction_pairs=%u\n", what.c_str(), scan.fma,
				            scan.product_sums, scan.exact_products);
				ok = false;
				continue;
			}
			const auto CheckMask = [&](const std::vector<uint32_t>& masked, const char* name) {
				if (masked.empty() || !KytyFuzz::Valid(masked, message)) {
					std::printf("mad-not-fused: FAILED, %s %s control is invalid: %s\n", what.c_str(), name, message.c_str());
					return false;
				}
				const auto masked_scan = ScanMad(masked);
				if (masked_scan.output_stores != 1u || masked_scan.fma != 0u ||
				    masked_scan.product_sums != 0u || masked_scan.exact_products != 0u) {
					std::printf("mad-not-fused: FAILED, %s %s dead arithmetic reached the export scan\n", what.c_str(), name);
					return false;
				}
				return true;
			};
			ok = CheckMask(MaskMadOutput(spirv, scan), "whole-export") && ok;
			ok = CheckMask(MaskMadComponent(spirv, scan), "component") && ok;
		}
	}
	return ok;
}

bool CorrelatedPhi() {
	using namespace KytyFuzz::IR;
	using Term = KytyFuzz::Recompiler::CFG::TerminatorKind;
	using Condition = KytyFuzz::Recompiler::CFG::BranchCondition;
	enum class Case { Correlated, Independent, Bypass, PreviousIteration, Conflict, Undef, UndefPredicate };
	for (const auto test: {Case::Correlated, Case::Independent, Case::Bypass, Case::PreviousIteration,
	                        Case::Conflict, Case::Undef, Case::UndefPredicate}) {
		Program program;
		program.user_data_count = 2;
		for (uint32_t id = 0; id < 9; ++id) {
			auto& block = *program.block_storage.emplace_back(std::make_unique<Block>());
			block.id = id;
			program.blocks.push_back(&block);
		}
		auto& entry   = *program.blocks[0];
		auto& header  = *program.blocks[1];
		auto& test_b  = *program.blocks[2];
		auto& restored = *program.blocks[3];
		auto& relay   = *program.blocks[4];
		auto& join    = *program.blocks[5];
		auto& restore = *program.blocks[6];
		auto& latch   = *program.blocks[7];
		auto& exit    = *program.blocks[8];
		const auto edge = [](Block& from, Block& yes, Block* no = nullptr, Value condition = {}) {
			from.terminator.kind = no == nullptr ? Term::Branch : Term::ConditionalBranch;
			from.terminator.true_block = &yes;
			from.terminator.false_block = no;
			from.condition = condition;
			from.AddBranch(&yes);
			if (no != nullptr) from.AddBranch(no);
		};
		const auto phi = [](Block& block, Type type) -> Inst& {
			return block.AppendNewInst(ValueOpcode::Phi, {}, static_cast<uint64_t>(type));
		};
		const auto emit = [](Block& block, ValueOpcode op, std::initializer_list<Value> args) {
			return Value(&block.AppendNewInst(op, args));
		};
		const auto user = [&](uint32_t index) {
			return emit(entry, ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(index))});
		};
		const auto runtime = user(0);
		const auto independent = emit(entry, ValueOpcode::INotEqual32, {user(1), Value(0u)});
		auto& carried = phi(header, Type::U32);
		auto& counter = phi(header, Type::U32);
		auto& previous = phi(header, Type::U1);
		const auto a = Value(&header.AppendNewInst(ValueOpcode::ConditionRef, {independent},
		                                          static_cast<uint64_t>(Condition::ExecNonZero)));
		const auto not_a = emit(header, ValueOpcode::LogicalNot, {a});
		const auto b = test == Case::UndefPredicate ? emit(header, ValueOpcode::UndefU1, {})
		                                           : emit(header, ValueOpcode::IEqual32, {Value(&counter), Value(0u)});
		auto selected = b;
		if (test == Case::Independent) selected = independent;
		if (test == Case::PreviousIteration) selected = Value(&previous);
		auto& relay_word = phi(relay, Type::U32);
		const auto not_b = emit(relay, ValueOpcode::LogicalNot, {selected});
		auto& word = phi(join, Type::U32);
		auto& route = phi(join, Type::U1);
		const auto guard = emit(join, ValueOpcode::LogicalOr, {not_a, Value(&route)});
		auto& next = phi(latch, Type::U32);
		const auto next_count = emit(latch, ValueOpcode::IAdd32, {Value(&counter), Value(1u)});
		const auto repeat = emit(latch, ValueOpcode::INotEqual32, {next_count, Value(2u)});
		edge(entry, header);
		edge(header, test_b, &join, a);
		edge(test_b, restored, &relay, b);
		edge(restored, relay);
		edge(relay, join);
		edge(join, restore, &latch, test == Case::Bypass ? Value(&route) : guard);
		edge(restore, latch);
		edge(latch, header, &exit, repeat);
		carried.AddPhiOperand(&entry, Value(17u));
		carried.AddPhiOperand(&latch, Value(&next));
		counter.AddPhiOperand(&entry, Value(0u));
		counter.AddPhiOperand(&latch, next_count);
		previous.AddPhiOperand(&entry, Value(true));
		previous.AddPhiOperand(&latch, b);
		relay_word.AddPhiOperand(&test_b, runtime);
		relay_word.AddPhiOperand(&restored, Value(&carried));
		word.AddPhiOperand(&header, runtime);
		word.AddPhiOperand(&relay, Value(&relay_word));
		route.AddPhiOperand(&header, Value(false));
		route.AddPhiOperand(&relay, not_b);
		auto restored_word = Value(&carried);
		if (test == Case::Conflict) restored_word = Value(19u);
		if (test == Case::Undef) restored_word = emit(restore, ValueOpcode::UndefU32, {});
		next.AddPhiOperand(&join, Value(&word));
		next.AddPhiOperand(&restore, restored_word);
		auto& output = exit.AppendNewInst(ValueOpcode::ReferenceU32, {Value(&next)});
		ValidateProgram(program);
		ConstantPropagationPass(program.blocks, 32);
		RemoveIdentities(program);
		ValidateProgram(program);
		const auto result = output.Arg(0);
		if (test == Case::Correlated ? result != Value(17u) : result.IsImmediate()) {
			std::printf("correlated-phi: FAILED for case %u\n", static_cast<unsigned>(test));
			return false;
		}
	}
	return true;
}

bool RowXmaskButterflyWaveReductions() {
	namespace IR = KytyFuzz::IR;
	enum class Case {
		Ok,
		SameHalf,
		Wave32SameRow,
		RowShrNonEndpoint,
		DynamicEndpoint,
		BoundControl,
		RowMask,
		BankMask,
		FetchInactive,
		Dpp8,
		UnsupportedOp,
	};
	struct Spec {
		const char*     name;
		uint32_t        wave_size;
		uint32_t        row_base;
		IR::ValueOpcode op;
		uint32_t        low_lane;
		uint32_t        high_lane;
		Case            kind;
		bool            expect_match;
		IR::ValueOpcode expect_op;
	};
	const std::array<Spec, 15> specs {{
	    {"w32_xmask_umin", 32u, 0x160u, IR::ValueOpcode::UMin32, 5u, 24u, Case::Ok, true, IR::ValueOpcode::SubgroupUMinU32},
	    {"w32_xmask_umax", 32u, 0x160u, IR::ValueOpcode::UMax32, 5u, 24u, Case::Ok, true, IR::ValueOpcode::SubgroupUMaxU32},
	    {"w32_xmask_or", 32u, 0x160u, IR::ValueOpcode::BitwiseOr32, 5u, 24u, Case::Ok, true, IR::ValueOpcode::SubgroupOrU32},
	    {"w64_xmask_umin", 64u, 0x160u, IR::ValueOpcode::UMin32, 5u, 56u, Case::Ok, true, IR::ValueOpcode::SubgroupUMinU32},
	    {"w64_shr_endpoints", 64u, 0x110u, IR::ValueOpcode::UMin32, 31u, 63u, Case::Ok, true, IR::ValueOpcode::SubgroupUMinU32},
	    {"w64_same_half", 64u, 0x160u, IR::ValueOpcode::UMin32, 32u, 56u, Case::SameHalf, false, IR::ValueOpcode::SubgroupUMinU32},
	    {"w32_same_row", 32u, 0x160u, IR::ValueOpcode::UMin32, 23u, 24u, Case::Wave32SameRow, false, IR::ValueOpcode::SubgroupUMinU32},
	    {"w64_shr_non_endpoint", 64u, 0x110u, IR::ValueOpcode::UMin32, 30u, 63u, Case::RowShrNonEndpoint, false, IR::ValueOpcode::SubgroupUMinU32},
	    {"dynamic_endpoint", 64u, 0x160u, IR::ValueOpcode::UMin32, 5u, 56u, Case::DynamicEndpoint, false, IR::ValueOpcode::SubgroupUMinU32},
	    {"bound_control", 64u, 0x160u, IR::ValueOpcode::UMin32, 5u, 56u, Case::BoundControl, false, IR::ValueOpcode::SubgroupUMinU32},
	    {"row_mask", 64u, 0x160u, IR::ValueOpcode::UMin32, 5u, 56u, Case::RowMask, false, IR::ValueOpcode::SubgroupUMinU32},
	    {"bank_mask", 64u, 0x160u, IR::ValueOpcode::UMin32, 5u, 56u, Case::BankMask, false, IR::ValueOpcode::SubgroupUMinU32},
	    {"fetch_inactive", 64u, 0x160u, IR::ValueOpcode::UMin32, 5u, 56u, Case::FetchInactive, false, IR::ValueOpcode::SubgroupUMinU32},
	    {"dpp8", 64u, 0x160u, IR::ValueOpcode::UMin32, 5u, 56u, Case::Dpp8, false, IR::ValueOpcode::SubgroupUMinU32},
	    {"unsupported_iadd", 64u, 0x160u, IR::ValueOpcode::IAdd32, 5u, 56u, Case::UnsupportedOp, false, IR::ValueOpcode::SubgroupUMinU32},
	}};
	for (const auto& s: specs) {
		IR::Program program;
		program.stage     = KytyFuzz::Gfx::ShaderType::Compute;
		program.wave_size = s.wave_size;
		program.block_storage.push_back(std::make_unique<IR::Block>());
		auto& block = *program.block_storage.back();
		program.blocks.push_back(&block);
		block.terminator.kind = KytyFuzz::Recompiler::CFG::TerminatorKind::Return;

		auto& lane = block.AppendNewInst(IR::ValueOpcode::LaneId);
		IR::Value cur(&lane);
		for (const uint32_t shift: {1u, 2u, 4u, 8u}) {
			IR::DppMoveFlags flags {};
			flags.control = s.row_base + shift;
			if (shift == 2u) {
				if (s.kind == Case::BoundControl) flags.bound_control = true;
				if (s.kind == Case::RowMask) flags.row_mask = 7u;
				if (s.kind == Case::BankMask) flags.bank_mask = 7u;
				if (s.kind == Case::FetchInactive) flags.fetch_inactive = true;
				if (s.kind == Case::Dpp8) flags.dpp8 = true;
			}
			auto& moved = block.AppendNewInst(IR::ValueOpcode::DppMoveU32, {cur, IR::Value(true)});
			moved.SetFlags(flags);
			auto& combined = block.AppendNewInst(s.op, {cur, IR::Value(&moved)});
			auto& updated  = block.AppendNewInst(IR::ValueOpcode::DppUpdateU32,
			                                     {IR::Value(&combined), cur, IR::Value(true)});
			updated.SetFlags(flags);
			cur = IR::Value(&updated);
		}
		if (s.wave_size == 64u) {
			IR::PermlaneFlags pflags {.x16 = true, .fetch_inactive = false, .bound_control = true};
			auto& cross = block.AppendNewInst(
			    IR::ValueOpcode::Permlane16U32,
			    {cur, IR::Value(UINT32_MAX), IR::Value(UINT32_MAX), IR::Value(true), cur});
			cross.SetFlags(pflags);
			auto& joined = block.AppendNewInst(s.op, {cur, IR::Value(&cross)});
			cur          = IR::Value(&joined);
		}
		const auto low_idx  = s.kind == Case::DynamicEndpoint ? IR::Value(&lane) : IR::Value(s.low_lane);
		auto&      low_read = block.AppendNewInst(IR::ValueOpcode::ReadLane, {cur, low_idx});
		auto&      hi_read  = block.AppendNewInst(IR::ValueOpcode::ReadLane, {cur, IR::Value(s.high_lane)});
		auto&      reduced  = block.AppendNewInst(s.op, {IR::Value(&low_read), IR::Value(&hi_read)});
		auto&      ref      = block.AppendNewInst(IR::ValueOpcode::ReferenceU32, {IR::Value(&reduced)});
		const auto stats    = IR::EliminateReadLane(program, s.wave_size);
		const uint32_t want = s.expect_match ? 1u : 0u;
		if (stats.rewritten_reductions != want) {
			std::printf("dpp-row-shift-bitfield-insert: FAILED %s expected %u rewrites, got %u\n",
			            s.name, want, stats.rewritten_reductions);
			return false;
		}
		if (s.expect_match) {
			const auto* inst = ref.Arg(0).Resolve().TryInstruction();
			if (inst == nullptr || inst->GetOpcode() != s.expect_op) {
				std::printf("dpp-row-shift-bitfield-insert: FAILED %s wrong reduced opcode\n", s.name);
				return false;
			}
		}
	}
	return true;
}

bool DppRowShiftBitFieldInsert() {
	struct WaveCase {
		uint8_t  mode;
		uint8_t  shape;
		uint32_t local_x;
	};
	const std::array<WaveCase, 2> cases {{{0x00u, 0x0fu, 64u}, {0x01u, 0x0bu, 32u}}};
	for (const uint32_t modifier: {0xff010100u, 0xff011100u}) {
		const std::vector<uint32_t> code = {
		    0x7e0202fau, modifier, 0xe0701000u, 0x80010100u, 0xbf810000u,
		};
		for (const auto& entry: cases) {
			std::string           refusal;
			bool                  emitted = false;
			std::vector<uint32_t> spirv;
			KytyFuzz::Run(code, entry.mode, entry.shape, &refusal, &emitted, nullptr, &spirv, entry.local_x);
			std::string validation;
			if (!emitted || !KytyFuzz::Valid(spirv, validation)) {
				std::printf("dpp-row-shift-bitfield-insert: FAILED mod=0x%08x wave=%u: %s %s\n",
				            modifier, entry.local_x, refusal.c_str(), validation.c_str());
				return false;
			}
			std::map<uint32_t, uint32_t> u32_consts;
			std::set<uint32_t>           bitfield_inserts;
			std::set<uint32_t>           lane_derived;
			bool                         has_shuffle = false;
			bool                         has_ballot_extract = false;
			for (size_t offset = 5u; offset < spirv.size();) {
				const uint32_t count = spirv[offset] >> 16u;
				if (count == 0u || count > spirv.size() - offset) return false;
				const auto opcode = static_cast<spv::Op>(spirv[offset] & 0xffffu);
				if (opcode == spv::OpConstant && count == 4u) {
					if (spirv[offset + 3u] == 0xfffffff0u) {
						std::printf("dpp-row-shift-bitfield-insert: FAILED unexpected 0xfffffff0u mask\n");
						return false;
					}
					u32_consts[spirv[offset + 2u]] = spirv[offset + 3u];
				} else if (opcode == spv::OpBitFieldInsert && count == 7u) {
					const auto off_it = u32_consts.find(spirv[offset + 5u]);
					const auto cnt_it = u32_consts.find(spirv[offset + 6u]);
					if (off_it != u32_consts.end() && off_it->second == 0u &&
					    cnt_it != u32_consts.end() && cnt_it->second == 4u) {
						bitfield_inserts.insert(spirv[offset + 2u]);
						lane_derived.insert(spirv[offset + 2u]);
					}
				} else if (opcode == spv::OpBitwiseAnd && count == 5u &&
				           (lane_derived.contains(spirv[offset + 3u]) ||
				            lane_derived.contains(spirv[offset + 4u]))) {
					lane_derived.insert(spirv[offset + 2u]);
				} else if (opcode == spv::OpGroupNonUniformShuffle && count == 6u &&
				           bitfield_inserts.contains(spirv[offset + 5u])) {
					has_shuffle = true;
				} else if (opcode == spv::OpGroupNonUniformBallotBitExtract && count == 6u &&
				           lane_derived.contains(spirv[offset + 5u])) {
					has_ballot_extract = true;
				}
				offset += count;
			}
			if (bitfield_inserts.empty() || !has_shuffle || !has_ballot_extract) {
				std::printf("dpp-row-shift-bitfield-insert: FAILED mod=0x%08x wave=%u missing BitFieldInsert use (%zu/%d/%d)\n",
				            modifier, entry.local_x, bitfield_inserts.size(), has_shuffle, has_ballot_extract);
				return false;
			}
		}
	}
	return RowXmaskButterflyWaveReductions();
}

bool UniformImageQuery() {
	namespace Gfx        = KytyFuzz::Gfx;
	namespace Recompiler = KytyFuzz::Recompiler;
	namespace IR         = KytyFuzz::IR;
	const auto compile = [](std::span<const uint32_t> words, bool runtime_sampler, bool subgroup_ballot,
	                        uint32_t wave_size, uint32_t host_subgroup_size,
	                        std::vector<uint32_t>& spirv) -> bool {
		Common::SoftExitScope soft;
		auto                  profile = KytyFuzz::Profile();
		profile.subgroup_ballot       = subgroup_ballot;
		const std::vector<uint32_t> user_data(16u, 0u);
		Gfx::ShaderComputeInputInfo compute {};
		compute.wave_size          = wave_size;
		compute.host_subgroup_size = host_subgroup_size;
		compute.threads_num[0]     = wave_size;
		compute.threads_num[1]     = 1u;
		compute.threads_num[2]     = 1u;
		compute.thread_ids_num     = 2u;
		compute.group_id[0] = compute.group_id[1] = compute.group_id[2] = true;
		compute.workgroup_register = 16u;
		Recompiler::CompileOptions options;
		options.stage                       = KytyFuzz::ShaderType::Compute;
		options.wave_size                   = wave_size;
		options.shader_hash                 = 0x1234567812345678ull;
		options.native_ray_tracing          = true;
		options.runtime_sampler_descriptors = runtime_sampler;
		options.profile                     = &profile;
		options.user_data                   = user_data;
		options.input_info.compute          = &compute;
		const auto source     = Recompiler::PrepareShaderSource(words, options);
		auto       translated = Recompiler::TranslateProgram(source.decoded, options);
		IR::ResourceSpecialization specialization;
		specialization.buffers.resize(translated.program.info.buffers.size());
		specialization.images.resize(translated.program.info.images.size());
		specialization.samplers.resize(translated.program.info.samplers.size());
		for (size_t k = 0; k < specialization.images.size(); ++k) {
			specialization.images[k].numeric_class        = Gfx::Prospero::TextureNumericClass::Float;
			specialization.images[k].dimension            = translated.program.info.images[k].dimension;
			specialization.images[k].table                = 0u;
			specialization.images[k].table_capacity       = 4u;
			specialization.images[k].table_mapping_offset = 0u;
			specialization.images[k].table_entry_mask     = 3u;
		}
		if (!IR::ResourceSpecializationFits(translated.program, specialization)) {
			std::printf("uniform-image-query: FAILED specialization did not fit\n");
			return false;
		}
		auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
		std::string validation;
		if (compiled.spirv.empty() || !KytyFuzz::Valid(compiled.spirv, validation)) {
			std::printf("uniform-image-query: FAILED invalid SPIR-V: %s\n", validation.c_str());
			return false;
		}
		spirv = std::move(compiled.spirv);
		return true;
	};
	const auto check_spirv = [](const std::vector<uint32_t>& spirv, bool expect_levels,
	                            bool expect_sample, bool expect_waterfall) -> bool {
		std::set<uint32_t>         nonuniform_ids;
		std::map<uint32_t, uint32_t> load_pointer;
		std::map<uint32_t, uint32_t> sampled_block;
		uint32_t                   current_block       = 0u;
		bool                       has_broadcast_first = false;
		bool                       has_query_size_lod  = false;
		bool                       has_query_levels    = false;
		bool                       has_sample          = false;
		for (size_t offset = 5u; offset < spirv.size();) {
			const uint32_t count = spirv[offset] >> 16u;
			if (count == 0u || count > spirv.size() - offset) return false;
			const auto opcode = static_cast<spv::Op>(spirv[offset] & 0xffffu);
			if (opcode == spv::OpDecorate && count >= 3u &&
			    spirv[offset + 2u] == spv::DecorationNonUniform) {
				nonuniform_ids.insert(spirv[offset + 1u]);
			} else if (opcode == spv::OpLabel && count == 2u) {
				current_block = spirv[offset + 1u];
			} else if (opcode == spv::OpLoad && count >= 4u) {
				load_pointer[spirv[offset + 2u]] = spirv[offset + 3u];
			} else if (opcode == spv::OpGroupNonUniformBroadcastFirst) {
				has_broadcast_first = true;
			} else if (opcode == spv::OpImageQuerySizeLod && count >= 4u) {
				has_query_size_lod = true;
				const uint32_t image = spirv[offset + 3u];
				const auto     ptr   = load_pointer.find(image);
				if (expect_waterfall &&
				    (nonuniform_ids.contains(image) ||
				     (ptr != load_pointer.end() && nonuniform_ids.contains(ptr->second)))) {
					std::printf("uniform-image-query: FAILED OpImageQuerySizeLod uses NonUniform image\n");
					return false;
				}
			} else if (opcode == spv::OpImageQueryLevels && count >= 4u) {
				has_query_levels = true;
				const uint32_t image = spirv[offset + 3u];
				const auto     ptr   = load_pointer.find(image);
				if (expect_waterfall &&
				    (nonuniform_ids.contains(image) ||
				     (ptr != load_pointer.end() && nonuniform_ids.contains(ptr->second)))) {
					std::printf("uniform-image-query: FAILED OpImageQueryLevels uses NonUniform image\n");
					return false;
				}
			} else if (opcode == spv::OpSampledImage && count >= 5u) {
				sampled_block[spirv[offset + 2u]] = current_block;
			} else if ((opcode == spv::OpImageSampleImplicitLod ||
			            opcode == spv::OpImageSampleExplicitLod ||
			            opcode == spv::OpImageSampleDrefImplicitLod ||
			            opcode == spv::OpImageSampleDrefExplicitLod) &&
			           count >= 4u) {
				has_sample = true;
				const auto it = sampled_block.find(spirv[offset + 3u]);
				if (it == sampled_block.end() || it->second != current_block) {
					std::printf("uniform-image-query: FAILED OpSampledImage crosses basic block\n");
					return false;
				}
			}
			offset += count;
		}
		if (has_broadcast_first != expect_waterfall || !has_query_size_lod ||
		    (expect_levels && !has_query_levels) || (expect_sample && !has_sample)) {
			std::printf("uniform-image-query: FAILED missing ops (%d/%d/%d/%d)\n",
			            has_broadcast_first, has_query_size_lod, has_query_levels, has_sample);
			return false;
		}
		return true;
	};
	std::vector<uint32_t> sample_words {
	    0x7e300500u, 0x7e340501u, 0x7e080d00u, 0x060808f0u, 0x100808ffu, 0x3c800000u, 0x7e0a02f0u, 0x340c0084u,
	    0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7e160280u, 0xbe830380u, 0xbf0a0203u, 0xbf84000du, 0x8f248503u,
	    0xf40c0200u, 0x48000000u, 0xbf8cc07fu, 0xf09c0f08u, 0x00c20004u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u,
	    0x3a14050au, 0x3a16070bu, 0x80038103u, 0xbf82fff1u, 0xe0781000u, 0x80010806u, 0xbf810000u,
	};
	std::vector<uint32_t> resinfo_words = sample_words;
	resinfo_words[19]                   = 0xf0380f08u;
	resinfo_words[20]                   = 0x00020004u;
	std::vector<uint32_t> spirv_resinfo;
	std::vector<uint32_t> spirv_sample;
	std::vector<uint32_t> spirv_no_ballot;
	std::vector<uint32_t> spirv_wave_split;
	if (!compile(resinfo_words, false, true, 32u, 32u, spirv_resinfo) ||
	    !check_spirv(spirv_resinfo, true, false, true)) {
		return false;
	}
	if (!compile(sample_words, true, true, 32u, 32u, spirv_sample) ||
	    !check_spirv(spirv_sample, false, true, true)) {
		return false;
	}
	if (!compile(sample_words, true, false, 32u, 32u, spirv_no_ballot) ||
	    !check_spirv(spirv_no_ballot, false, true, false)) {
		return false;
	}
	if (!compile(sample_words, true, true, 64u, 32u, spirv_wave_split) ||
	    !check_spirv(spirv_wave_split, false, true, false)) {
		return false;
	}
	return true;
}

bool QueuedUserRequeue() {
	using namespace KytyFuzz::IR;
	using Term = KytyFuzz::Recompiler::CFG::TerminatorKind;
	const auto link = [](Block& from, Block& yes, Block* no = nullptr, Value condition = {}) {
		from.terminator.kind        = no == nullptr ? Term::Branch : Term::ConditionalBranch;
		from.terminator.true_block  = &yes;
		from.terminator.false_block = no;
		from.condition              = condition;
		from.AddBranch(&yes);
		if (no != nullptr) from.AddBranch(no);
	};

	{
		Program program;
		program.user_data_count = 1;
		for (uint32_t id = 0; id < 4; ++id) {
			auto& block = *program.block_storage.emplace_back(std::make_unique<Block>());
			block.id = id;
			program.blocks.push_back(&block);
		}
		auto& entry  = *program.blocks[0];
		auto& header = *program.blocks[1];
		auto& latch  = *program.blocks[2];
		auto& exit   = *program.blocks[3];
		const Value runtime(&entry.AppendNewInst(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(0u))}));
		const Value loop_cond(&entry.AppendNewInst(ValueOpcode::INotEqual32, {runtime, Value(0u)}));
		const auto  phi_flags = static_cast<uint64_t>(Type::U32);
		auto& w_phi   = header.AppendNewInst(ValueOpcode::Phi, {}, phi_flags);
		auto& phi_mid = header.AppendNewInst(ValueOpcode::Phi, {}, phi_flags);
		auto& phi_a   = header.AppendNewInst(ValueOpcode::Phi, {}, phi_flags);
		auto& shifted = header.AppendNewInst(ValueOpcode::ShiftLeftLogical32, {runtime, Value(&phi_a)});
		auto& extracted = header.AppendNewInst(ValueOpcode::BitFieldUExtract,
		                                       {Value(&shifted), Value(&w_phi), Value(4u)});
		auto& w_next   = latch.AppendNewInst(ValueOpcode::IAdd32, {Value(&w_phi), Value(0u)});
		auto& mid_next = latch.AppendNewInst(ValueOpcode::IAdd32, {Value(&phi_mid), Value(0u)});
		link(entry, header);
		link(header, latch);
		link(latch, header, &exit, loop_cond);
		w_phi.AddPhiOperand(&entry, Value(0u));
		w_phi.AddPhiOperand(&latch, Value(&w_next));
		phi_mid.AddPhiOperand(&entry, Value(8u));
		phi_mid.AddPhiOperand(&latch, Value(&mid_next));
		phi_a.AddPhiOperand(&entry, Value(8u));
		phi_a.AddPhiOperand(&latch, Value(&phi_mid));
		auto& output = exit.AppendNewInst(ValueOpcode::ReferenceU32, {Value(&extracted)});
		ValidateProgram(program);
		ConstantPropagationPass(program.blocks, 64);
		RemoveIdentities(program);
		ValidateProgram(program);
		if (output.Arg(0) != Value(0u)) {
			std::printf("queued-user-requeue: FAILED, extract did not fold to 0\n");
			return false;
		}
	}

	{
		Program program;
		program.user_data_count = 1;
		for (uint32_t id = 0; id < 5; ++id) {
			auto& block = *program.block_storage.emplace_back(std::make_unique<Block>());
			block.id = id;
			program.blocks.push_back(&block);
		}
		auto& entry  = *program.blocks[0];
		auto& header = *program.blocks[1];
		auto& inner  = *program.blocks[2];
		auto& latch  = *program.blocks[3];
		auto& exit   = *program.blocks[4];
		const Value runtime(&entry.AppendNewInst(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(0u))}));
		const Value loop_cond(&entry.AppendNewInst(ValueOpcode::INotEqual32, {runtime, Value(0u)}));
		const auto  phi_flags = static_cast<uint64_t>(Type::U32);
		auto& phi_outer = header.AppendNewInst(ValueOpcode::Phi, {}, phi_flags);
		auto& phi_inner = inner.AppendNewInst(ValueOpcode::Phi, {}, phi_flags);
		auto& zero      = inner.AppendNewInst(ValueOpcode::IAdd32, {Value(0u), Value(0u)});
		auto& eq        = inner.AppendNewInst(ValueOpcode::IEqual32, {Value(&zero), Value(0u)});
		auto& sel       = inner.AppendNewInst(ValueOpcode::SelectU32, {Value(&eq), Value(&phi_outer), runtime});
		link(entry, header);
		link(header, inner);
		link(inner, inner, &latch, loop_cond);
		link(latch, header, &exit, loop_cond);
		phi_outer.AddPhiOperand(&entry, runtime);
		phi_outer.AddPhiOperand(&latch, Value(&phi_inner));
		phi_inner.AddPhiOperand(&header, Value(&phi_outer));
		phi_inner.AddPhiOperand(&inner, Value(&sel));
		auto& output = exit.AppendNewInst(ValueOpcode::ReferenceU32, {Value(&phi_inner)});
		ValidateProgram(program);
		ConstantPropagationPass(program.blocks, 64);
		RemoveIdentities(program);
		ValidateProgram(program);
		if (output.Arg(0) != runtime) {
			std::printf("queued-user-requeue: FAILED, two-phi cycle did not fold to runtime\n");
			return false;
		}
	}

	return true;
}

bool StructuredJumpTables() {
	namespace Recompiler = KytyFuzz::Recompiler;
	namespace IR         = KytyFuzz::IR;
	const auto sop2      = [](uint32_t op, uint32_t sdst, uint32_t ssrc0, uint32_t ssrc1) {
        return (2u << 30u) | (op << 23u) | (sdst << 16u) | (ssrc1 << 8u) | ssrc0;
	};
	const auto sop1 = [](uint32_t op, uint32_t sdst, uint32_t ssrc0) {
		return 0xbe800000u | (sdst << 16u) | (op << 8u) | ssrc0;
	};
	const auto sopp = [](uint32_t op, uint32_t simm16) {
		return 0xbf800000u | (op << 16u) | (simm16 & 0xffffu);
	};
	const auto smem0 = [](uint32_t op, uint32_t sdata, uint32_t sbase_pair) {
		return 0xf4000000u | (op << 18u) | (sdata << 6u) | sbase_pair;
	};
	const auto smem1 = [](uint32_t soffset, uint32_t offset) {
		return (soffset << 25u) | (offset & 0x1fffffu);
	};
	constexpr uint32_t                literal = 255u;
	constexpr std::array<uint32_t, 5> entry_bodies {0u, 1u, 2u, 1u, 3u};
	std::vector<uint32_t>             code;
	code.push_back(sop2(0x07u, 0u, 4u, 0x80u + 4u));
	code.push_back(sop2(0x1eu, 0u, 0u, 0x80u + 3u));
	code.push_back(sop1(0x1fu, 8u, 0u));
	const auto table_base = static_cast<uint32_t>(code.size()) * 4u;
	code.push_back(sop2(0x00u, 8u, 8u, literal));
	const auto table_literal = code.size();
	code.push_back(0u);
	code.push_back(sop2(0x04u, 9u, 9u, 0x80u));
	code.push_back(smem0(0x01u, 12u, 4u));
	code.push_back(smem1(0u, 0u));
	code.push_back(sopp(0x0cu, 0u));
	code.push_back(sop1(0x1fu, 10u, 0u));
	const auto target_base = static_cast<uint32_t>(code.size()) * 4u;
	code.push_back(sop2(0x00u, 10u, 10u, 12u));
	code.push_back(sop2(0x04u, 11u, 11u, 13u));
	code.push_back(sop1(0x20u, 0u, 10u));
	std::vector<uint32_t> body_pcs;
	std::vector<size_t>   exits;
	for (uint32_t body = 0u; body < 4u; ++body) {
		body_pcs.push_back(static_cast<uint32_t>(code.size()) * 4u);
		code.push_back(0x7e0202ffu);
		code.push_back(0x100u + body);
		if (body + 1u == 4u) continue;
		exits.push_back(code.size());
		code.push_back(0u);
	}
	for (const auto exit: exits) {
		code[exit] = sopp(0x02u, static_cast<uint32_t>(code.size() - exit - 1u));
	}
	code.push_back(0xe0701000u);
	code.push_back(0x80000100u);
	code.push_back(0xbf810000u);
	code[table_literal] = static_cast<uint32_t>(code.size()) * 4u - table_base;
	for (const auto body: entry_bodies) {
		code.push_back(body_pcs[body] - target_base);
		code.push_back(0u);
	}

	const auto compile = [&](bool structured) -> bool {
		auto profile = KytyFuzz::Profile();
		KytyFuzz::Gfx::ShaderComputeInputInfo compute {};
		compute.threads_num[0] = 64u;
		compute.threads_num[1] = 1u;
		compute.threads_num[2] = 1u;
		compute.thread_ids_num = 1u;
		compute.wave_size      = 64u;
		std::array<uint32_t, 16> user_data {};
		user_data[0] = 0x00000000u;
		user_data[1] = 0x00000001u;
		user_data[2] = 0x00000100u;
		user_data[3] = 0x00027000u;
		Recompiler::CompileOptions options;
		options.stage                  = KytyFuzz::ShaderType::Compute;
		options.wave_size              = 64u;
		options.shader_hash            = 0x1978197819781978ull;
		options.structured_jump_tables = structured;
		options.profile                = &profile;
		options.user_data              = user_data;
		options.input_info.compute     = &compute;
		const auto source     = Recompiler::PrepareShaderSource(code, options);
		auto       translated = Recompiler::TranslateProgram(source.decoded, options);
		IR::ResourceSpecialization specialization;
		specialization.buffers.resize(translated.program.info.buffers.size());
		specialization.images.resize(translated.program.info.images.size());
		specialization.samplers.resize(translated.program.info.samplers.size());
		if (!IR::ResourceSpecializationFits(translated.program, specialization)) {
			std::printf("structured-jump-tables: FAILED specialization did not fit (structured=%u)\n",
			            structured ? 1u : 0u);
			return false;
		}
		auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
		std::string validation;
		if (compiled.spirv.empty() || !KytyFuzz::Valid(compiled.spirv, validation)) {
			std::printf("structured-jump-tables: FAILED invalid SPIR-V (structured=%u): %s\n",
			            structured ? 1u : 0u, validation.c_str());
			return false;
		}
		bool has_switch = false;
		bool has_loop   = false;
		for (size_t offset = 5u; offset < compiled.spirv.size();) {
			const uint32_t count = compiled.spirv[offset] >> 16u;
			if (count == 0u || count > compiled.spirv.size() - offset) return false;
			const auto opcode = static_cast<spv::Op>(compiled.spirv[offset] & 0xffffu);
			has_switch |= opcode == spv::OpSwitch;
			has_loop |= opcode == spv::OpLoopMerge;
			offset += count;
		}
		if (structured && (has_switch || has_loop)) {
			std::printf("structured-jump-tables: FAILED structured mode emitted switch=%u loop=%u\n",
			            has_switch ? 1u : 0u, has_loop ? 1u : 0u);
			return false;
		}
		if (!structured && !has_switch) {
			std::printf("structured-jump-tables: FAILED dispatcher mode missing OpSwitch\n");
			return false;
		}
		return true;
	};
	return compile(true) && compile(false);
}

bool NonNanF32MinMaxAndMed3() {
	namespace Gfx        = KytyFuzz::Gfx;
	namespace Recompiler = KytyFuzz::Recompiler;
	namespace IR         = KytyFuzz::IR;
	using FloatMinMax    = Recompiler::Spirv::FloatMinMax;
	const auto compile   = [](std::span<const uint32_t> words, FloatMinMax mode,
	                        std::vector<uint32_t>& spirv) -> bool {
		Common::SoftExitScope soft;
		auto                  profile = KytyFuzz::Profile();
		profile.float_min_max         = mode;
		profile.relaxed_float         = false;
		std::vector<uint32_t> user_data(16u, 0u);
		user_data[8]  = 0x10000u;
		user_data[9]  = 0u;
		user_data[10] = 4096u;
		user_data[11] = 0xfacu | (4u << 12u) | (1u << 24u) | (3u << 28u);
		Gfx::ShaderComputeInputInfo compute {};
		compute.wave_size          = 64;
		compute.host_subgroup_size = 64;
		compute.threads_num[0]     = 64;
		compute.threads_num[1]     = 1;
		compute.threads_num[2]     = 1;
		compute.thread_ids_num     = 1;
		Recompiler::CompileOptions options;
		options.stage              = KytyFuzz::ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = 0x99f32001ull;
		options.profile            = &profile;
		options.user_data          = user_data;
		options.input_info.compute = &compute;
		const auto source     = Recompiler::PrepareShaderSource(words, options);
		auto       translated = Recompiler::TranslateProgram(source.decoded, options);
		IR::ResourceSpecialization specialization;
		specialization.buffers.resize(translated.program.info.buffers.size());
		auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
		std::string validation;
		if (compiled.spirv.empty() || !KytyFuzz::Valid(compiled.spirv, validation)) {
			std::printf("non-nan-f32-minmax-med3: FAILED invalid SPIR-V: %s\n", validation.c_str());
			return false;
		}
		spirv = std::move(compiled.spirv);
		return true;
	};
	struct Counts {
		uint32_t isnan     = 0;
		uint32_t nmin      = 0;
		uint32_t nmax      = 0;
		uint32_t order_key = 0;
	};
	const auto scan = [](const std::vector<uint32_t>& spirv) -> Counts {
		Counts c {};
		for (size_t off = 5u; off < spirv.size();) {
			const uint32_t cnt = spirv[off] >> 16u;
			if (cnt == 0u || off + cnt > spirv.size()) break;
			const auto op = static_cast<spv::Op>(spirv[off] & 0xffffu);
			if (op == spv::OpIsNan) ++c.isnan;
			else if (op == spv::OpExtInst && cnt >= 6u) {
				if (spirv[off + 4u] == 79u) ++c.nmin;
				if (spirv[off + 4u] == 80u) ++c.nmax;
			} else if (op == spv::OpConstant && cnt == 4u && spirv[off + 3u] == 0x7fffffu) {
				++c.order_key;
			}
			off += cnt;
		}
		return c;
	};
	const std::vector<uint32_t> const_clamp {
	    0x7e000200u, 0x20080080u, 0x1e0808f2u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> var_max {
	    0x7e000200u, 0x7e020201u, 0x20080101u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> med3_const {
	    0x7e000200u, 0xd5570004u, 0x03c90100u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> med3_vars {
	    0x7e000200u, 0x7e020201u, 0x7e040202u, 0xd5570004u, 0x040a0300u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	std::vector<uint32_t> spv;
	if (!compile(const_clamp, FloatMinMax::OtherNanSelect, spv)) return false;
	const auto c1 = scan(spv);
	if (c1.isnan != 0u || c1.nmax != 1u || c1.nmin != 1u) {
		std::printf("non-nan-f32-minmax-med3: FAILED const_clamp isnan=%u nmax=%u nmin=%u\n",
		            c1.isnan, c1.nmax, c1.nmin);
		return false;
	}
	if (!compile(var_max, FloatMinMax::OtherNanSelect, spv)) return false;
	const auto c2 = scan(spv);
	if (c2.isnan != 2u || c2.nmax != 1u) {
		std::printf("non-nan-f32-minmax-med3: FAILED var_max isnan=%u nmax=%u\n", c2.isnan, c2.nmax);
		return false;
	}
	if (!compile(med3_const, FloatMinMax::OtherNanSelect, spv)) return false;
	const auto c3 = scan(spv);
	if (c3.isnan != 0u || c3.order_key != 0u || c3.nmax != 1u || c3.nmin != 1u) {
		std::printf("non-nan-f32-minmax-med3: FAILED med3_const isnan=%u ok=%u nmax=%u nmin=%u\n",
		            c3.isnan, c3.order_key, c3.nmax, c3.nmin);
		return false;
	}
	if (!compile(med3_vars, FloatMinMax::OtherNanSelect, spv)) return false;
	const auto c4 = scan(spv);
	if (c4.order_key == 0u) {
		std::printf("non-nan-f32-minmax-med3: FAILED med3_vars lost exact order-key path\n");
		return false;
	}
	if (!compile(med3_const, FloatMinMax::Cascade, spv)) return false;
	const auto c5 = scan(spv);
	if (c5.order_key == 0u) {
		std::printf("non-nan-f32-minmax-med3: FAILED med3_const Cascade lost order-key path\n");
		return false;
	}
	return true;
}

bool F32ToIntFastPaths() {
	namespace Recompiler = KytyFuzz::Recompiler;
	namespace IR         = KytyFuzz::IR;
	namespace Gfx        = KytyFuzz::Gfx;
	const auto compile   = [](std::span<const uint32_t> words, std::vector<uint32_t>& spirv) -> bool {
		Common::SoftExitScope soft;
		auto                  profile = KytyFuzz::Profile();
		profile.float_min_max         = Recompiler::Spirv::FloatMinMax::OtherNanSelect;
		profile.relaxed_float         = false;
		std::vector<uint32_t> user_data(16u, 0u);
		user_data[8]  = 0x10000u;
		user_data[9]  = 0u;
		user_data[10] = 4096u;
		user_data[11] = 0xfacu | (4u << 12u) | (1u << 24u) | (3u << 28u);
		Gfx::ShaderComputeInputInfo compute {};
		compute.wave_size          = 64;
		compute.host_subgroup_size = 64;
		compute.threads_num[0]     = 64;
		compute.threads_num[1]     = 1;
		compute.threads_num[2]     = 1;
		compute.thread_ids_num     = 1;
		Recompiler::CompileOptions options;
		options.stage              = KytyFuzz::ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = 0x99f32002ull;
		options.profile            = &profile;
		options.user_data          = user_data;
		options.input_info.compute = &compute;
		const auto source     = Recompiler::PrepareShaderSource(words, options);
		auto       translated = Recompiler::TranslateProgram(source.decoded, options);
		IR::ResourceSpecialization specialization;
		specialization.buffers.resize(translated.program.info.buffers.size());
		auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
		std::string validation;
		if (compiled.spirv.empty() || !KytyFuzz::Valid(compiled.spirv, validation)) {
			std::printf("f32-to-int-fast-paths: FAILED invalid SPIR-V: %s\n", validation.c_str());
			return false;
		}
		spirv = std::move(compiled.spirv);
		return true;
	};
	struct Counts {
		uint32_t isnan  = 0;
		uint32_t nclamp = 0;
		uint32_t f2u    = 0;
		uint32_t f2s    = 0;
	};
	const auto scan = [](const std::vector<uint32_t>& spirv) -> Counts {
		Counts c {};
		for (size_t off = 5u; off < spirv.size();) {
			const uint32_t cnt = spirv[off] >> 16u;
			if (cnt == 0u || off + cnt > spirv.size()) break;
			const auto op = static_cast<spv::Op>(spirv[off] & 0xffffu);
			if (op == spv::OpIsNan) ++c.isnan;
			else if (op == spv::OpConvertFToU) ++c.f2u;
			else if (op == spv::OpConvertFToS) ++c.f2s;
			else if (op == spv::OpExtInst && cnt >= 6u && spirv[off + 4u] == 81u) ++c.nclamp;
			off += cnt;
		}
		return c;
	};
	const std::vector<uint32_t> sat_u32 {
	    0x7e000200u, 0xd5038004u, 0x00010100u, 0x7e080f04u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> sat_s32 {
	    0x7e000200u, 0xd5038004u, 0x00010100u, 0x7e081104u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> non_nan_u32 {
	    0x7e000200u, 0x20080080u, 0x7e080f04u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> raw_u32 {
	    0x7e000200u, 0x7e080f00u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	std::vector<uint32_t> spv;
	if (!compile(sat_u32, spv)) return false;
	const auto c1 = scan(spv);
	if (c1.isnan != 0u || c1.nclamp != 1u || c1.f2u != 1u) {
		std::printf("f32-to-int-fast-paths: FAILED sat_u32 isnan=%u nclamp=%u f2u=%u\n",
		            c1.isnan, c1.nclamp, c1.f2u);
		return false;
	}
	if (!compile(sat_s32, spv)) return false;
	const auto c2 = scan(spv);
	if (c2.isnan != 0u || c2.nclamp != 1u || c2.f2s != 1u) {
		std::printf("f32-to-int-fast-paths: FAILED sat_s32 isnan=%u nclamp=%u f2s=%u\n",
		            c2.isnan, c2.nclamp, c2.f2s);
		return false;
	}
	if (!compile(non_nan_u32, spv)) return false;
	const auto c3 = scan(spv);
	if (c3.isnan != 0u || c3.nclamp != 1u || c3.f2u != 1u) {
		std::printf("f32-to-int-fast-paths: FAILED non_nan_u32 isnan=%u nclamp=%u f2u=%u\n",
		            c3.isnan, c3.nclamp, c3.f2u);
		return false;
	}
	if (!compile(raw_u32, spv)) return false;
	const auto c4 = scan(spv);
	if (c4.isnan != 1u || c4.nclamp != 1u || c4.f2u != 1u) {
		std::printf("f32-to-int-fast-paths: FAILED raw_u32 isnan=%u nclamp=%u f2u=%u\n",
		            c4.isnan, c4.nclamp, c4.f2u);
		return false;
	}
	return true;
}

bool DenormElisionMinMaxSat() {
	namespace Recompiler = KytyFuzz::Recompiler;
	namespace IR         = KytyFuzz::IR;
	namespace Gfx        = KytyFuzz::Gfx;
	const auto compile   = [](std::span<const uint32_t> words, std::vector<uint32_t>& spirv) -> bool {
		Common::SoftExitScope soft;
		auto                  profile = KytyFuzz::Profile();
		profile.float_min_max         = Recompiler::Spirv::FloatMinMax::OtherNanSelect;
		profile.relaxed_float         = false;
		std::vector<uint32_t> user_data(16u, 0u);
		user_data[8]  = 0x10000u;
		user_data[9]  = 0u;
		user_data[10] = 4096u;
		user_data[11] = 0xfacu | (4u << 12u) | (1u << 24u) | (3u << 28u);
		Gfx::ShaderComputeInputInfo compute {};
		compute.wave_size          = 64;
		compute.host_subgroup_size = 64;
		compute.threads_num[0]     = 64;
		compute.threads_num[1]     = 1;
		compute.threads_num[2]     = 1;
		compute.thread_ids_num     = 1;
		Recompiler::CompileOptions options;
		options.stage              = KytyFuzz::ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = 0x99f32003ull;
		options.profile            = &profile;
		options.user_data          = user_data;
		options.input_info.compute = &compute;
		const auto source     = Recompiler::PrepareShaderSource(words, options);
		auto       translated = Recompiler::TranslateProgram(source.decoded, options);
		IR::ResourceSpecialization specialization;
		specialization.buffers.resize(translated.program.info.buffers.size());
		auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
		std::string validation;
		if (compiled.spirv.empty() || !KytyFuzz::Valid(compiled.spirv, validation)) {
			std::printf("denorm-elision-minmax-sat: FAILED invalid SPIR-V: %s\n", validation.c_str());
			return false;
		}
		spirv = std::move(compiled.spirv);
		return true;
	};
	const auto count_min_normal_const = [](const std::vector<uint32_t>& spirv) -> uint32_t {
		uint32_t n = 0;
		for (size_t off = 5u; off < spirv.size();) {
			const uint32_t cnt = spirv[off] >> 16u;
			if (cnt == 0u || off + cnt > spirv.size()) break;
			const auto op = static_cast<spv::Op>(spirv[off] & 0xffffu);
			if (op == spv::OpConstant && cnt == 4u && spirv[off + 3u] == 0x00800000u) ++n;
			off += cnt;
		}
		return n;
	};
	const std::vector<uint32_t> max_from_u32 {
	    0x7e000200u, 0x7e000d00u, 0x200800f2u, 0x7e085504u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> raw_rcp {
	    0x7e000200u, 0x7e085500u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	std::vector<uint32_t> spv;
	if (!compile(max_from_u32, spv)) return false;
	if (count_min_normal_const(spv) != 0u) {
		std::printf("denorm-elision-minmax-sat: FAILED max_from_u32 still emitted denorm flush\n");
		return false;
	}
	if (!compile(raw_rcp, spv)) return false;
	if (count_min_normal_const(spv) == 0u) {
		std::printf("denorm-elision-minmax-sat: FAILED raw_rcp lost denorm flush\n");
		return false;
	}
	return true;
}

bool F32RangeAndSelectCse() {
	namespace Recompiler = KytyFuzz::Recompiler;
	namespace IR         = KytyFuzz::IR;
	namespace Gfx        = KytyFuzz::Gfx;
	const auto compile   = [](std::span<const uint32_t> words, std::vector<uint32_t>& spirv) -> bool {
		Common::SoftExitScope soft;
		auto                  profile = KytyFuzz::Profile();
		profile.float_min_max         = Recompiler::Spirv::FloatMinMax::OtherNanSelect;
		profile.relaxed_float         = false;
		std::vector<uint32_t> user_data(16u, 0u);
		user_data[8]  = 0x10000u;
		user_data[9]  = 0u;
		user_data[10] = 4096u;
		user_data[11] = 0xfacu | (4u << 12u) | (1u << 24u) | (3u << 28u);
		Gfx::ShaderComputeInputInfo compute {};
		compute.wave_size          = 64;
		compute.host_subgroup_size = 64;
		compute.threads_num[0]     = 64;
		compute.threads_num[1]     = 1;
		compute.threads_num[2]     = 1;
		compute.thread_ids_num     = 1;
		Recompiler::CompileOptions options;
		options.stage              = KytyFuzz::ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = 0x99f32004ull;
		options.profile            = &profile;
		options.user_data          = user_data;
		options.input_info.compute = &compute;
		const auto source     = Recompiler::PrepareShaderSource(words, options);
		auto       translated = Recompiler::TranslateProgram(source.decoded, options);
		IR::ResourceSpecialization specialization;
		specialization.buffers.resize(translated.program.info.buffers.size());
		auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
		std::string validation;
		if (compiled.spirv.empty() || !KytyFuzz::Valid(compiled.spirv, validation)) {
			std::printf("f32-range-and-select-cse: FAILED invalid SPIR-V: %s\n", validation.c_str());
			return false;
		}
		spirv = std::move(compiled.spirv);
		return true;
	};
	struct Counts {
		uint32_t isnan          = 0;
		uint32_t nclamp         = 0;
		uint32_t nmax           = 0;
		uint32_t select         = 0;
		uint32_t fge            = 0;
		uint32_t fabs           = 0;
		uint32_t min_norm_const = 0;
	};
	const auto scan = [](const std::vector<uint32_t>& spirv) -> Counts {
		Counts c {};
		for (size_t off = 5u; off < spirv.size();) {
			const uint32_t cnt = spirv[off] >> 16u;
			if (cnt == 0u || off + cnt > spirv.size()) break;
			const auto op = static_cast<spv::Op>(spirv[off] & 0xffffu);
			if (op == spv::OpIsNan) ++c.isnan;
			else if (op == spv::OpSelect) ++c.select;
			else if (op == spv::OpFOrdGreaterThanEqual) ++c.fge;
			else if (op == spv::OpConstant && cnt == 4u && spirv[off + 3u] == 0x00800000u) ++c.min_norm_const;
			else if (op == spv::OpExtInst && cnt >= 6u && spirv[off + 4u] == GLSLstd450FAbs) ++c.fabs;
			else if (op == spv::OpExtInst && cnt >= 6u && spirv[off + 4u] == 81u) ++c.nclamp;
			else if (op == spv::OpExtInst && cnt >= 6u && spirv[off + 4u] == 80u) ++c.nmax;
			off += cnt;
		}
		return c;
	};
	const std::vector<uint32_t> sat_mul_add_u32 {
	    0x7e000200u, 0xd5038004u, 0x00010100u, 0x100808ffu, 0x437f0000u, 0x060808f2u, 0x7e080f04u,
	    0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> clamp_s32 {
	    0x7e000200u, 0x200800ffu, 0xc2c80000u, 0x1e0808ffu, 0x42c80000u, 0x7e081104u,
	    0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> med3_u32 {
	    0x7e000200u, 0x7e0202ffu, 0x447fc000u, 0xd5570004u, 0x04050100u, 0x7e080f04u,
	    0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> overflow_u32 {
	    0x7e000200u, 0xd5038004u, 0x00010100u, 0x100808ffu, 0x4f9502f9u, 0x7e080f04u,
	    0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> lower_only_u32 {
	    0x7e000200u, 0xd5038004u, 0x00010100u, 0x060808f3u, 0x7e080f04u,
	    0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> rcp_ge_one {
	    0x7e000200u, 0xd5038004u, 0x00010100u, 0x060808f4u, 0x7e085504u,
	    0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> cmp_ge_one {
	    0x7e000200u, 0x7e020281u, 0xd5038004u, 0x00010100u, 0x060808f2u,
	    0x7c020900u, 0x02080280u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	std::vector<uint32_t> spv;
	if (!compile(sat_mul_add_u32, spv)) return false;
	const auto c1 = scan(spv);
	if (c1.nclamp != 1u || c1.isnan != 0u || c1.fge != 0u) {
		std::printf("f32-range-and-select-cse: FAILED sat_mul_add_u32 nclamp=%u isnan=%u fge=%u\n",
		            c1.nclamp, c1.isnan, c1.fge);
		return false;
	}
	if (!compile(clamp_s32, spv)) return false;
	const auto c2 = scan(spv);
	if (c2.nclamp != 0u || c2.isnan != 0u || c2.fge != 0u) {
		std::printf("f32-range-and-select-cse: FAILED clamp_s32 nclamp=%u isnan=%u fge=%u select=%u\n",
		            c2.nclamp, c2.isnan, c2.fge, c2.select);
		return false;
	}
	if (!compile(med3_u32, spv)) return false;
	const auto c3 = scan(spv);
	if (c3.nclamp != 0u || c3.isnan != 0u || c3.fge != 0u) {
		std::printf("f32-range-and-select-cse: FAILED med3_u32 nclamp=%u isnan=%u fge=%u select=%u\n",
		            c3.nclamp, c3.isnan, c3.fge, c3.select);
		return false;
	}
	if (!compile(overflow_u32, spv)) return false;
	const auto c4 = scan(spv);
	if (c4.fge == 0u) {
		std::printf("f32-range-and-select-cse: FAILED overflow_u32 lost upper-bound guard\n");
		return false;
	}
	if (!compile(lower_only_u32, spv)) return false;
	const auto c5 = scan(spv);
	if (c5.nmax == 0u || c5.fge != 0u || c5.isnan != 0u) {
		std::printf("f32-range-and-select-cse: FAILED lower_only_u32 nmax=%u fge=%u isnan=%u\n",
		            c5.nmax, c5.fge, c5.isnan);
		return false;
	}
	if (!compile(rcp_ge_one, spv)) return false;
	const auto c6 = scan(spv);
	if (c6.min_norm_const != 0u) {
		std::printf("f32-range-and-select-cse: FAILED rcp_ge_one still emitted denorm flush\n");
		return false;
	}
	if (!compile(cmp_ge_one, spv)) return false;
	const auto c7 = scan(spv);
	if (c7.fabs != 0u || c7.min_norm_const != 0u) {
		std::printf("f32-range-and-select-cse: FAILED cmp_ge_one fabs=%u min_norm_const=%u\n",
		            c7.fabs, c7.min_norm_const);
		return false;
	}
	return true;
}

bool SpirvEmitterCseAndRuntimeAddr() {
	namespace Recompiler = KytyFuzz::Recompiler;
	namespace IR         = KytyFuzz::IR;
	namespace Gfx        = KytyFuzz::Gfx;
	const auto compile   = [](std::span<const uint32_t> words, std::vector<uint32_t>& spirv) -> bool {
		Common::SoftExitScope soft;
		auto                  profile = KytyFuzz::Profile();
		profile.float_min_max         = Recompiler::Spirv::FloatMinMax::OtherNanSelect;
		profile.relaxed_float         = false;
		std::vector<uint32_t> user_data(16u, 0u);
		user_data[8]  = 0x10000u;
		user_data[9]  = 0u;
		user_data[10] = 4096u;
		user_data[11] = 0xfacu | (4u << 12u) | (1u << 24u) | (3u << 28u);
		Gfx::ShaderComputeInputInfo compute {};
		compute.wave_size          = 64;
		compute.host_subgroup_size = 64;
		compute.threads_num[0]     = 64;
		compute.threads_num[1]     = 1;
		compute.threads_num[2]     = 1;
		compute.thread_ids_num     = 1;
		Recompiler::CompileOptions options;
		options.stage              = KytyFuzz::ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = 0x99f32005ull;
		options.profile            = &profile;
		options.user_data          = user_data;
		options.input_info.compute = &compute;
		const auto source     = Recompiler::PrepareShaderSource(words, options);
		auto       translated = Recompiler::TranslateProgram(source.decoded, options);
		IR::ResourceSpecialization specialization;
		specialization.buffers.resize(translated.program.info.buffers.size());
		auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
		std::string validation;
		if (compiled.spirv.empty() || !KytyFuzz::Valid(compiled.spirv, validation)) {
			std::printf("spirv-emitter-cse-and-runtime-addr: FAILED invalid SPIR-V: %s\n", validation.c_str());
			return false;
		}
		spirv = std::move(compiled.spirv);
		return true;
	};
	struct Counts {
		uint32_t fabs          = 0;
		uint32_t fmul_zero     = 0;
		uint32_t push_loads    = 0;
		uint32_t mask_align4   = 0;
		uint32_t mask_low2     = 0;
	};
	const auto scan = [](const std::vector<uint32_t>& spirv) -> Counts {
		Counts c {};
		std::set<uint32_t> f32_zero_ids;
		std::set<uint32_t> u32_mask_align4_ids;
		std::set<uint32_t> u32_mask_low2_ids;
		std::set<uint32_t> push_ptr_types;
		std::set<uint32_t> push_vars;
		std::set<uint32_t> push_ptrs;
		for (size_t off = 5u; off < spirv.size();) {
			const uint32_t cnt = spirv[off] >> 16u;
			if (cnt == 0u || off + cnt > spirv.size()) break;
			const auto op = static_cast<spv::Op>(spirv[off] & 0xffffu);
			if (op == spv::OpConstant && cnt == 4u && spirv[off + 3u] == 0u) {
				f32_zero_ids.insert(spirv[off + 2u]);
			} else if (op == spv::OpConstant && cnt == 4u && spirv[off + 3u] == ~3u) {
				u32_mask_align4_ids.insert(spirv[off + 2u]);
			} else if (op == spv::OpConstant && cnt == 4u && spirv[off + 3u] == 3u) {
				u32_mask_low2_ids.insert(spirv[off + 2u]);
			} else if (op == spv::OpTypePointer && cnt == 4u && spirv[off + 2u] == spv::StorageClassPushConstant) {
				push_ptr_types.insert(spirv[off + 1u]);
			} else if (op == spv::OpVariable && cnt >= 4u && spirv[off + 3u] == spv::StorageClassPushConstant) {
				push_vars.insert(spirv[off + 2u]);
			} else if (op == spv::OpAccessChain && cnt >= 4u &&
			           (push_vars.contains(spirv[off + 3u]) || push_ptr_types.contains(spirv[off + 1u]))) {
				push_ptrs.insert(spirv[off + 2u]);
			} else if (op == spv::OpLoad && cnt >= 4u && push_ptrs.contains(spirv[off + 3u])) {
				++c.push_loads;
			} else if (op == spv::OpExtInst && cnt >= 6u && spirv[off + 4u] == GLSLstd450FAbs) {
				++c.fabs;
			} else if (op == spv::OpFMul && cnt == 5u &&
			           (f32_zero_ids.contains(spirv[off + 3u]) || f32_zero_ids.contains(spirv[off + 4u]))) {
				++c.fmul_zero;
			} else if (op == spv::OpBitwiseAnd && cnt == 5u) {
				if (u32_mask_align4_ids.contains(spirv[off + 4u])) ++c.mask_align4;
				if (u32_mask_low2_ids.contains(spirv[off + 4u])) ++c.mask_low2;
			}
			off += cnt;
		}
		return c;
	};
	const std::vector<uint32_t> shared_denorm_flush {
	    0x7e000200u, 0x7e085500u, 0x7e0a6700u, 0x06080b04u,
	    0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> bitcast_cancel_and_fabs_cse {
	    0x7e000200u, 0x7e020281u, 0x7e085500u, 0x7c040080u, 0x020a0280u, 0x06080b04u,
	    0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> s0_once {
	    0x7e000200u, 0x06080100u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	const std::vector<uint32_t> s0_twice {
	    0x7e000200u, 0x7e020200u, 0x06080300u, 0xe0780000u, 0x80020400u, 0xbf810000u,
	};
	std::vector<uint32_t> spv;
	if (!compile(shared_denorm_flush, spv)) return false;
	const auto c1 = scan(spv);
	if (c1.fabs != 1u || c1.fmul_zero != 1u) {
		std::printf("spirv-emitter-cse-and-runtime-addr: FAILED shared_denorm_flush fabs=%u fmul_zero=%u\n",
		            c1.fabs, c1.fmul_zero);
		return false;
	}
	if (!compile(bitcast_cancel_and_fabs_cse, spv)) return false;
	const auto c2 = scan(spv);
	if (c2.fabs != 1u) {
		std::printf("spirv-emitter-cse-and-runtime-addr: FAILED bitcast_cancel_and_fabs_cse fabs=%u\n", c2.fabs);
		return false;
	}
	if (!compile(s0_once, spv)) return false;
	const auto c3a = scan(spv);
	if (!compile(s0_twice, spv)) return false;
	const auto c3b = scan(spv);
	if (c3b.push_loads != c3a.push_loads) {
		std::printf("spirv-emitter-cse-and-runtime-addr: FAILED shader_data_cse once=%u twice=%u\n",
		            c3a.push_loads, c3b.push_loads);
		return false;
	}
	{
		Common::SoftExitScope soft;
		IR::Program program;
		program.stage           = Gfx::ShaderType::Compute;
		program.wave_size       = 64u;
		program.user_data_count = 16u;
		program.block_storage.push_back(std::make_unique<IR::Block>());
		auto& block = *program.block_storage.back();
		program.blocks.push_back(&block);
		block.terminator.kind = Recompiler::CFG::TerminatorKind::Return;
		auto& s8  = block.AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(8u))});
		auto& s9  = block.AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(9u))});
		auto& s10 = block.AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(10u))});
		auto& s11 = block.AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(11u))});
		auto& buf = block.AppendNewInst(IR::ValueOpcode::GetBufferResource,
		                                {IR::Value(&s8), IR::Value(&s9), IR::Value(&s10), IR::Value(&s11)});
		IR::MemoryInfo mem {};
		mem.kind        = IR::ResourceKind::Buffer;
		mem.resource    = 0u;
		mem.data_dwords = 1u;
		mem.idxen       = true;
		mem.offen       = true;
		mem.offset      = 0u;
		program.memory_info.push_back(mem);
		auto& idx = block.AppendNewInst(IR::ValueOpcode::GetBuiltin,
		                                {IR::Value(static_cast<uint32_t>(IR::StageInputKind::GlobalInvocationId)),
		                                 IR::Value(0u)});
		auto& val = block.AppendNewInst(IR::ValueOpcode::LoadBufferU32,
		                                {IR::Value(&buf), IR::Value(&idx), IR::Value(0u), IR::Value(0u),
		                                 IR::Value(true)},
		                                std::bit_cast<uint64_t>(IR::MemoryFlags {.index = 0u}));
		IR::MemoryInfo store_mem = mem;
		program.memory_info.push_back(store_mem);
		block.AppendNewInst(IR::ValueOpcode::StoreBufferU32,
		                    {IR::Value(&buf), IR::Value(&idx), IR::Value(4u), IR::Value(0u),
		                     IR::Value(&val), IR::Value(true)},
		                    std::bit_cast<uint64_t>(IR::MemoryFlags {.index = 1u}));
		IR::BufferResource br {};
		br.source           = UINT32_MAX;
		br.descriptor_index = 0u;
		br.packed_stride    = IR::RuntimeBufferAddressing | IR::RuntimeBufferStride | IR::ExactBufferBounds;
		br.written          = true;
		program.info.buffers.push_back(br);
		Gfx::ShaderComputeInputInfo compute {};
		compute.wave_size          = 64u;
		compute.host_subgroup_size = 64u;
		compute.threads_num[0]     = 64u;
		compute.threads_num[1]     = 1u;
		compute.threads_num[2]     = 1u;
		compute.thread_ids_num     = 1u;
		program.srt_plan_complete          = true;
		program.resource_tracking_complete = true;
		IR::CollectShaderInfo(program, {.compute = &compute});
		if (!program.info.buffers.empty()) {
			program.info.buffers[0].source        = UINT32_MAX;
			program.info.buffers[0].packed_stride =
			    IR::RuntimeBufferAddressing | IR::RuntimeBufferStride | IR::ExactBufferBounds;
		}
		const auto profile = KytyFuzz::Profile();
		const auto rt_spv  = Recompiler::Spirv::EmitProgram(program, {.compute = &compute}, 0u, profile);
		std::string validation;
		if (rt_spv.empty() || !KytyFuzz::Valid(rt_spv, validation)) {
			std::printf("spirv-emitter-cse-and-runtime-addr: FAILED runtime_addr invalid SPIR-V: %s\n",
			            validation.c_str());
			return false;
		}
		const auto c4 = scan(rt_spv);
		if (c4.mask_align4 != 0u || c4.mask_low2 != 0u) {
			std::printf("spirv-emitter-cse-and-runtime-addr: FAILED runtime_addr_unswizzled align4=%u low2=%u\n",
			            c4.mask_align4, c4.mask_low2);
			return false;
		}
	}
	{
		const auto emit_bitcast_chain = [](bool with_chain, uint32_t& out_bitcasts) -> bool {
			Common::SoftExitScope soft;
			IR::Program program;
			program.stage     = Gfx::ShaderType::Pixel;
			program.wave_size = 64u;
			program.block_storage.push_back(std::make_unique<IR::Block>());
			auto& block = *program.block_storage.back();
			program.blocks.push_back(&block);
			block.terminator.kind = Recompiler::CFG::TerminatorKind::Return;
			auto& u0 = block.AppendNewInst(
			    IR::ValueOpcode::GetBuiltin,
			    {IR::Value(static_cast<uint32_t>(IR::StageInputKind::FragCoord)), IR::Value(0u)});
			IR::Value result(&u0);
			if (with_chain) {
				auto& f1 = block.AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&u0)});
				auto& u2 = block.AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&f1)});
				auto& f3 = block.AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&u2)});
				auto& u4 = block.AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&f3)});
				result   = IR::Value(&u4);
			}
			auto& out = block.AppendNewInst(
			    IR::ValueOpcode::CompositeConstructU32x4,
			    {result, IR::Value(0u), IR::Value(0u), IR::Value(0x3f800000u)});
			program.export_info.push_back({IR::ExportTargetKind::Mrt, 0u, 0xfu, false, false});
			block.AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out), IR::Value(true)},
			                    std::bit_cast<uint64_t>(IR::ExportFlags {.index = 0u}));
			Gfx::ShaderPixelInputInfo pixel {};
			pixel.wave_size             = 64u;
			pixel.target_shader_mask    = 0xfu;
			pixel.target_output_mode[0] = 9u;
			pixel.target_export_mapping.fill({});
			program.srt_plan_complete          = true;
			program.resource_tracking_complete = true;
			IR::CollectShaderInfo(program, {.pixel = &pixel});
			const auto profile = KytyFuzz::Profile();
			const auto bc_spv  = Recompiler::Spirv::EmitProgram(program, {.pixel = &pixel},
			                                                    IR::PushData::PixelStart, profile);
			std::string validation;
			if (bc_spv.empty() || !KytyFuzz::Valid(bc_spv, validation)) {
				std::printf("spirv-emitter-cse-and-runtime-addr: FAILED bitcast_roundtrip invalid SPIR-V: %s\n",
				            validation.c_str());
				return false;
			}
			out_bitcasts = 0u;
			for (size_t off = 5u; off < bc_spv.size();) {
				const uint32_t cnt = bc_spv[off] >> 16u;
				if (cnt == 0u || off + cnt > bc_spv.size()) break;
				if (static_cast<spv::Op>(bc_spv[off] & 0xffffu) == spv::OpBitcast) ++out_bitcasts;
				off += cnt;
			}
			return true;
		};
		uint32_t base_bitcasts  = 0u;
		uint32_t chain_bitcasts = 0u;
		if (!emit_bitcast_chain(false, base_bitcasts) || !emit_bitcast_chain(true, chain_bitcasts)) {
			return false;
		}
		if (chain_bitcasts > base_bitcasts + 1u) {
			std::printf("spirv-emitter-cse-and-runtime-addr: FAILED bitcast_roundtrip_cancel base=%u chain=%u\n",
			            base_bitcasts, chain_bitcasts);
			return false;
		}
	}
	return true;
}

bool CoherentNoVolatileAndSubgroupOpts() {
	namespace Recompiler = KytyFuzz::Recompiler;
	namespace IR         = KytyFuzz::IR;
	namespace Gfx        = KytyFuzz::Gfx;
	struct ScanResult {
		uint32_t volatile_loads   = 0;
		uint32_t volatile_stores  = 0;
		uint32_t coherent_decs    = 0;
		uint32_t member_coherent  = 0;
		uint32_t shuffle          = 0;
		uint32_t shuffle_xor      = 0;
		uint32_t quad_broadcast   = 0;
		uint32_t broadcast        = 0;
	};
	const auto scan = [](const std::vector<uint32_t>& spv) -> ScanResult {
		ScanResult r {};
		for (size_t off = 5u; off < spv.size();) {
			const uint32_t cnt = spv[off] >> 16u;
			if (cnt == 0u || off + cnt > spv.size()) break;
			const auto op = static_cast<spv::Op>(spv[off] & 0xffffu);
			if (op == spv::OpLoad && cnt >= 5u && (spv[off + 4u] & spv::MemoryAccessVolatileMask) != 0u) {
				++r.volatile_loads;
			} else if (op == spv::OpStore && cnt >= 4u &&
			           (spv[off + 3u] & spv::MemoryAccessVolatileMask) != 0u) {
				++r.volatile_stores;
			} else if (op == spv::OpDecorate && cnt >= 3u && spv[off + 2u] == spv::DecorationCoherent) {
				++r.coherent_decs;
			} else if (op == spv::OpMemberDecorate && cnt >= 4u &&
			           spv[off + 3u] == spv::DecorationCoherent) {
				++r.member_coherent;
			} else if (op == spv::OpGroupNonUniformShuffle) {
				++r.shuffle;
			} else if (op == spv::OpGroupNonUniformShuffleXor) {
				++r.shuffle_xor;
			} else if (op == spv::OpGroupNonUniformQuadBroadcast) {
				++r.quad_broadcast;
			} else if (op == spv::OpGroupNonUniformBroadcast) {
				++r.broadcast;
			}
			off += cnt;
		}
		return r;
	};
	const auto pack_flags = [](const auto& flags) -> uint64_t {
		uint64_t raw = 0u;
		static_assert(sizeof(flags) <= sizeof(raw));
		std::memcpy(&raw, &flags, sizeof(flags));
		return raw;
	};
	const auto make_block = [](IR::Program& program, uint32_t start_pc, uint32_t end_pc) -> IR::Block& {
		program.block_storage.push_back(std::make_unique<IR::Block>());
		auto& block    = *program.block_storage.back();
		block.id       = static_cast<uint32_t>(program.blocks.size());
		block.start_pc = start_pc;
		block.end_pc   = end_pc;
		program.blocks.push_back(&block);
		return block;
	};
	const auto emit_coherent_case = [&](bool in_loop, bool with_barrier, bool table_mode,
	                                    ScanResult& out) -> bool {
		Common::SoftExitScope soft;
		IR::Program           program;
		program.stage       = KytyFuzz::ShaderType::Compute;
		program.wave_size   = 64u;
		program.shader_hash = 0x55c0de00ull + (in_loop ? 1u : 0u) + (with_barrier ? 2u : 0u) +
		                      (table_mode ? 4u : 0u);
		program.table_mode  = table_mode;
		IR::BufferResource buf {};
		buf.source           = 0u;
		buf.descriptor_index = 0u;
		buf.written          = true;
		program.info.buffers.push_back(buf);
		if (table_mode) {
			program.table_plan.buffers.push_back({});
		}
		auto& entry  = make_block(program, 0u, 4u);
		auto& header = make_block(program, 4u, 6u);
		auto& body   = make_block(program, 6u, 12u);
		auto& exit   = make_block(program, 12u, 16u);
		entry.terminator.kind       = Recompiler::CFG::TerminatorKind::Branch;
		entry.terminator.true_block = &header;
		entry.AddBranch(&header);
		header.terminator.kind       = Recompiler::CFG::TerminatorKind::Branch;
		header.terminator.true_block = &body;
		header.AddBranch(&body);
		IR::Block* latch = nullptr;
		if (in_loop) {
			latch                            = &make_block(program, 10u, 12u);
			header.terminator.loop_header    = true;
			header.terminator.merge_block    = &exit;
			header.terminator.continue_block = latch;
		}
		program.memory_info.push_back({.kind        = IR::ResourceKind::Buffer,
		                               .resource    = 0u,
		                               .data_dwords = 1u,
		                               .coherent    = true});
		program.memory_info.push_back({.kind        = IR::ResourceKind::Buffer,
		                               .resource    = 0u,
		                               .data_dwords = 1u,
		                               .coherent    = true});
		auto& res = entry.AppendNewInst(
		    IR::ValueOpcode::GetBufferResource,
		    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& load = body.AppendNewInst(
		    IR::ValueOpcode::LoadBufferU32,
		    {IR::Value(&res), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(true)},
		    pack_flags(IR::MemoryFlags {.index = 0u}));
		body.AppendNewInst(
		    IR::ValueOpcode::StoreBufferU32,
		    {IR::Value(&res), IR::Value(0u), IR::Value(4u), IR::Value(0u), IR::Value(&load), IR::Value(true)},
		    pack_flags(IR::MemoryFlags {.index = 1u}));
		if (with_barrier) {
			body.AppendNewInst(IR::ValueOpcode::Barrier, {});
		}
		if (in_loop) {
			auto& cond                  = body.AppendNewInst(IR::ValueOpcode::IEqual32, {IR::Value(&load), IR::Value(0u)});
			body.condition              = IR::Value(&cond);
			body.terminator.kind        = Recompiler::CFG::TerminatorKind::ConditionalBranch;
			body.terminator.true_block  = latch;
			body.terminator.false_block = &exit;
			body.AddBranch(latch);
			body.AddBranch(&exit);
			latch->terminator.kind       = Recompiler::CFG::TerminatorKind::Branch;
			latch->terminator.true_block = &header;
			latch->AddBranch(&header);
		} else {
			body.terminator.kind       = Recompiler::CFG::TerminatorKind::Branch;
			body.terminator.true_block = &exit;
			body.AddBranch(&exit);
		}
		exit.terminator.kind = Recompiler::CFG::TerminatorKind::Return;
		Gfx::ShaderComputeInputInfo compute {};
		compute.wave_size          = 64u;
		compute.host_subgroup_size = 64u;
		compute.threads_num[0]     = 64u;
		compute.threads_num[1]     = 1u;
		compute.threads_num[2]     = 1u;
		program.srt_plan_complete          = true;
		program.resource_tracking_complete = true;
		IR::CollectShaderInfo(program, {.compute = &compute});
		const auto profile = KytyFuzz::Profile();
		const auto spv     = Recompiler::Spirv::EmitProgram(program, {.compute = &compute}, 0u, profile);
		std::string validation;
		if (spv.empty() || !KytyFuzz::Valid(spv, validation)) {
			std::printf("coherent-no-volatile-and-subgroup: FAILED invalid SPIR-V (loop=%d bar=%d tbl=%d): %s\n",
			            in_loop, with_barrier, table_mode, validation.c_str());
			return false;
		}
		out = scan(spv);
		return true;
	};
	for (const bool table_mode: {false, true}) {
		ScanResult straight {};
		ScanResult poll {};
		ScanResult synced {};
		if (!emit_coherent_case(false, false, table_mode, straight) ||
		    !emit_coherent_case(true, false, table_mode, poll) ||
		    !emit_coherent_case(true, true, table_mode, synced)) {
			return false;
		}
		const bool has_coherent = table_mode ? (straight.member_coherent != 0u) : (straight.coherent_decs != 0u);
		if (!has_coherent || straight.volatile_loads != 0u || straight.volatile_stores != 0u) {
			std::printf("coherent-no-volatile-and-subgroup: FAILED straight tbl=%d vload=%u vstore=%u coh=%u mcoh=%u\n",
			            table_mode, straight.volatile_loads, straight.volatile_stores,
			            straight.coherent_decs, straight.member_coherent);
			return false;
		}
		if (poll.volatile_loads == 0u || poll.volatile_stores != 0u) {
			std::printf("coherent-no-volatile-and-subgroup: FAILED poll tbl=%d vload=%u vstore=%u\n",
			            table_mode, poll.volatile_loads, poll.volatile_stores);
			return false;
		}
		if (synced.volatile_loads != 0u || synced.volatile_stores != 0u) {
			std::printf("coherent-no-volatile-and-subgroup: FAILED synced tbl=%d vload=%u vstore=%u\n",
			            table_mode, synced.volatile_loads, synced.volatile_stores);
			return false;
		}
	}
	{
		Common::SoftExitScope soft;
		IR::Program           program;
		program.stage       = KytyFuzz::ShaderType::Compute;
		program.wave_size   = 64u;
		program.shader_hash = 0x55c0de99ull;
		IR::BufferResource buf {};
		buf.source           = 0u;
		buf.descriptor_index = 0u;
		buf.written          = true;
		program.info.buffers.push_back(buf);
		program.memory_info.push_back({.kind = IR::ResourceKind::Buffer, .resource = 0u, .data_dwords = 1u});
		auto& block = make_block(program, 0u, 32u);
		auto& lane  = block.AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& dpp_xor = block.AppendNewInst(
		    IR::ValueOpcode::DppMoveU32, {IR::Value(&lane), IR::Value(true)},
		    pack_flags(IR::DppMoveFlags {.control = 0xb1u, .fetch_inactive = true}));
		auto& dpp_quad = block.AppendNewInst(
		    IR::ValueOpcode::DppMoveU32, {IR::Value(&dpp_xor), IR::Value(true)},
		    pack_flags(IR::DppMoveFlags {.control = 0x55u, .fetch_inactive = true}));
		auto& perm = block.AppendNewInst(
		    IR::ValueOpcode::Permlane16U32,
		    {IR::Value(&dpp_quad), IR::Value(0x76543210u), IR::Value(0xfedcba98u), IR::Value(true),
		     IR::Value(0u)},
		    pack_flags(IR::PermlaneFlags {.x16 = true, .fetch_inactive = true}));
		auto& res = block.AppendNewInst(
		    IR::ValueOpcode::GetBufferResource,
		    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& bcast = block.AppendNewInst(IR::ValueOpcode::ReadLane, {IR::Value(&perm), IR::Value(37u)});
		block.AppendNewInst(
		    IR::ValueOpcode::StoreBufferU32,
		    {IR::Value(&res), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(&bcast), IR::Value(true)},
		    pack_flags(IR::MemoryFlags {.index = 0u}));
		block.terminator.kind = Recompiler::CFG::TerminatorKind::Return;
		Gfx::ShaderComputeInputInfo compute {};
		compute.wave_size          = 64u;
		compute.host_subgroup_size = 32u;
		compute.threads_num[0]     = 64u;
		compute.threads_num[1]     = 1u;
		compute.threads_num[2]     = 1u;
		program.srt_plan_complete          = true;
		program.resource_tracking_complete = true;
		IR::CollectShaderInfo(program, {.compute = &compute});
		const auto profile = KytyFuzz::Profile();
		const auto spv     = Recompiler::Spirv::EmitProgram(program, {.compute = &compute}, 0u, profile);
		std::string validation;
		if (spv.empty() || !KytyFuzz::Valid(spv, validation)) {
			std::printf("coherent-no-volatile-and-subgroup: FAILED subgroup invalid SPIR-V: %s\n",
			            validation.c_str());
			return false;
		}
		const auto r = scan(spv);
		if (r.shuffle != 0u || r.shuffle_xor != 4u || r.quad_broadcast != 2u || r.broadcast != 1u) {
			std::printf("coherent-no-volatile-and-subgroup: FAILED subgroup counts shuf=%u xor=%u quad=%u bcast=%u\n",
			            r.shuffle, r.shuffle_xor, r.quad_broadcast, r.broadcast);
			return false;
		}
	}
	return true;
}

}

int main(int argc, char** argv) {
	bool found = argc < 2;
	if (argc < 2 || std::string_view(argv[1]) == "barrier-diagnostics") {
		found = true;
		if (!BarrierDiagnostics()) return 1;
		std::printf("barrier-diagnostics: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "fixed-loop-tail") {
		found = true;
		if (!TestFixedLoopTail()) {
			std::printf("fixed-loop-tail: FAILED\n");
			return 1;
		}
		std::printf("fixed-loop-tail: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "loop-guard-barriers") {
		found = true;
		if (!TestLoopGuardBarriers()) {
			std::printf("loop-guard-barriers: FAILED\n");
			return 1;
		}
		std::printf("loop-guard-barriers: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "float-mode-bits") {
		found = true;
		if (!FloatModeBits()) return 1;
		std::printf("float-mode-bits: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "ported-opcodes") {
		found = true;
		if (!PortedOpcodes()) return 1;
		std::printf("ported-opcodes: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "flat-offsets") {
		found = true;
		if (!FlatOffsets()) return 1;
		std::printf("flat-offsets: ok\n");
	}
	if (argc >= 2 && std::string_view(argv[1]) == "sampler-spill-phi") {
		found = true;
		if (!SamplerSpillPhi()) return 1;
		std::printf("sampler-spill-phi: ok\n");
	}
	if (argc >= 2 && std::string_view(argv[1]) == "image-spill-other-lane") {
		found = true;
		if (!ImageSpillOtherLane()) return 1;
		std::printf("image-spill-other-lane: ok\n");
	}
	if (argc >= 2 && std::string_view(argv[1]) == "phi-reachability") {
		found = true;
		Common::SoftExitScope soft;
		try {
			if (!PhiReachability()) return 1;
		} catch (const std::exception& error) {
			std::printf("phi-reachability: FAILED: %s\n", error.what());
			return 1;
		}
		std::printf("phi-reachability: ok\n");
	}
	if (argc >= 2 && std::string_view(argv[1]) == "correlated-phi") {
		Common::SoftExitScope soft;
		try {
			if (!CorrelatedPhi()) return 1;
		} catch (const std::exception& error) {
			std::printf("correlated-phi: FAILED: %s\n", error.what());
			return 1;
		}
		std::printf("correlated-phi: ok\n");
		return 0;
	}
	if (argc < 2 || std::string_view(argv[1]) == "queued-user-requeue") {
		found = true;
		Common::SoftExitScope soft;
		try {
			if (!QueuedUserRequeue()) return 1;
		} catch (const std::exception& error) {
			std::printf("queued-user-requeue: FAILED: %s\n", error.what());
			return 1;
		}
		std::printf("queued-user-requeue: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "min-lod-feature") {
		found = true;
		if (!MinLodFeature()) return 1;
		std::printf("min-lod-feature: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "normalized-format-exact-spirv") {
		found = true;
		if (!NormalizedFormatExactSpirv()) return 1;
		std::printf("normalized-format-exact-spirv: ok\n");
	}
	for (const auto& entry: Cases) {
		if (argc >= 2 && std::string_view(argv[1]) != entry.name) continue;
		found = true;
		bool emitted = false;
		std::vector<uint32_t> spirv;
		auto profile = KytyFuzz::Profile();
		profile.compute_derivative_quads = entry.quads_supported;
		KytyFuzz::Run(entry.words, entry.mode, entry.shape, nullptr, &emitted, &profile,
		              entry.execution_mode == 0u ? nullptr : &spirv);
		if (entry.requires_spirv && !emitted) {
			std::printf("%s: FAILED, did not emit SPIR-V\n", entry.name);
			return 1;
		}
		if (entry.execution_mode != 0u && !HasExecutionMode(spirv, entry.execution_mode)) {
			std::printf("%s: FAILED, missing execution mode %u\n", entry.name, entry.execution_mode);
			return 1;
		}
		std::printf("%s: ok\n", entry.name);
	}
	for (const auto& entry: Refusals) {
		if (argc >= 2 && std::string_view(argv[1]) != entry.name) continue;
		found = true;
		std::string refusal;
		auto profile = KytyFuzz::Profile();
		profile.compute_derivative_linear = entry.linear_supported;
		KytyFuzz::Run(entry.words, entry.mode, entry.shape, &refusal, nullptr, &profile,
		              nullptr, entry.compute_local_x);
		if (refusal.find(entry.reason) == std::string::npos) {
			std::printf("%s: FAILED, refusal \"%s\" instead of \"%s\"\n", entry.name, refusal.c_str(), entry.reason);
			return 1;
		}
		std::printf("%s: ok\n", entry.name);
	}
	if (argc < 2 || std::string_view(argv[1]) == "mad-not-fused") {
		found = true;
		if (!MadNotFused()) return 1;
		std::printf("mad-not-fused: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "dpp-row-shift-bitfield-insert") {
		found = true;
		if (!DppRowShiftBitFieldInsert()) return 1;
		std::printf("dpp-row-shift-bitfield-insert: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "uniform-image-query") {
		found = true;
		if (!UniformImageQuery()) return 1;
		std::printf("uniform-image-query: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "structured-jump-tables") {
		found = true;
		if (!StructuredJumpTables()) return 1;
		std::printf("structured-jump-tables: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "non-nan-f32-minmax-med3") {
		found = true;
		if (!NonNanF32MinMaxAndMed3()) return 1;
		std::printf("non-nan-f32-minmax-med3: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "f32-to-int-fast-paths") {
		found = true;
		if (!F32ToIntFastPaths()) return 1;
		std::printf("f32-to-int-fast-paths: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "denorm-elision-minmax-sat") {
		found = true;
		if (!DenormElisionMinMaxSat()) return 1;
		std::printf("denorm-elision-minmax-sat: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "f32-range-and-select-cse") {
		found = true;
		if (!F32RangeAndSelectCse()) return 1;
		std::printf("f32-range-and-select-cse: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "spirv-emitter-cse-and-runtime-addr") {
		found = true;
		if (!SpirvEmitterCseAndRuntimeAddr()) return 1;
		std::printf("spirv-emitter-cse-and-runtime-addr: ok\n");
	}
	if (argc < 2 || std::string_view(argv[1]) == "coherent-no-volatile-and-subgroup") {
		found = true;
		if (!CoherentNoVolatileAndSubgroupOpts()) return 1;
		std::printf("coherent-no-volatile-and-subgroup: ok\n");
	}
	if (!found) {
		std::printf("kyty_shim_recompiler_robustness: unknown case %s\n", argv[1]);
		return 2;
	}
	std::printf("kyty_shim_recompiler_robustness: ok\n");
	return 0;
}
