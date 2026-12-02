#include "SamplerSpillProgram.hpp"
#include "ShaderRecompilerRun.hpp"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "spirv/unified1/GLSL.std.450.h"
#include "spirv/unified1/spirv.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <map>
#include <memory>
#include <set>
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
	if (!found) {
		std::printf("kyty_shim_recompiler_robustness: unknown case %s\n", argv[1]);
		return 2;
	}
	std::printf("kyty_shim_recompiler_robustness: ok\n");
	return 0;
}
