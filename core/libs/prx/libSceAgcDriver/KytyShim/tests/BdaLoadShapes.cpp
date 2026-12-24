#include "common/assert.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderCompiler.h"

#include "spirv-tools/libspirv.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace IR         = Recompiler::IR;

constexpr std::array<uint32_t, 18> FormatLoadCode {
    0xbe840300u, 0xbe850301u, 0xbe880302u, 0xbe890303u, 0xf4040180u, 0xfa000000u, 0xf4000281u, 0xfa000000u, 0xbe8b03ffu,
    0x31014facu, 0xbf8cc07fu, 0x34020084u, 0xe00c1100u, 0x80010201u, 0xbf8c3f70u, 0xe0781100u, 0x80020201u, 0xbf810000u,
};

constexpr std::array<uint32_t, 18> CoherentRawLoadCode {
    0xbe840300u, 0xbe850301u, 0xbe880302u, 0xbe890303u, 0xf4040180u, 0xfa000000u, 0xf4000281u, 0xfa000000u, 0xbe8b03ffu,
    0x31014facu, 0xbf8cc07fu, 0x34020084u, 0xe0305100u, 0x80010201u, 0xbf8c3f70u, 0xe0701100u, 0x80020201u, 0xbf810000u,
};

constexpr std::array<uint32_t, 17> AddressLoadCode {
    0xbe880302u, 0xbe890303u, 0xf4000281u, 0xfa000000u, 0xbe8b03ffu, 0x31014facu, 0x34020083u, 0xdc348000u, 0x02000001u,
    0xbf8c3f70u, 0xdc308000u, 0x047d0002u, 0x340a0082u, 0xbf8c0070u, 0xe0701100u, 0x80020405u, 0xbf810000u,
};

constexpr std::array<uint32_t, 17> ByteAddressLoadCode {
    0xbe880302u, 0xbe890303u, 0xf4000281u, 0xfa000000u, 0xbe8b03ffu, 0x31014facu, 0x34020083u, 0xdc348000u, 0x02000001u,
    0xbf8c3f70u, 0xdc208000u, 0x047d0002u, 0x340a0082u, 0xbf8c0070u, 0xe0701100u, 0x80020405u, 0xbf810000u,
};

constexpr std::array<uint32_t, 17> CoherentByteAddressLoadCode {
    0xbe880302u, 0xbe890303u, 0xf4000281u, 0xfa000000u, 0xbe8b03ffu, 0x31014facu, 0x34020083u, 0xdc348000u, 0x02000001u,
    0xbf8c3f70u, 0xdc209000u, 0x047d0002u, 0x340a0082u, 0xbf8c0070u, 0xe0701100u, 0x80020405u, 0xbf810000u,
};

constexpr size_t GuestBytes = 0x4000u;

alignas(4096) std::array<uint32_t, GuestBytes / 4u> g_guest {};

const uint64_t GuestRegion = reinterpret_cast<uint64_t>(g_guest.data());
const uint64_t InputBuffer = GuestRegion + 0x1000u;
const uint64_t OutputBuffer = GuestRegion + 0x2000u;

int g_failures = 0;

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "FAILED: %s\n", what.c_str());
	g_failures++;
}

bool ReadMemory(void*, uint64_t address, std::span<uint32_t> values) {
	for (size_t index = 0; index < values.size(); ++index) {
		const auto at = address + index * 4u;
		values[index] = at >= GuestRegion && at + 4u <= GuestRegion + GuestBytes ? g_guest[(at - GuestRegion) / 4u] : 0u;
	}
	return true;
}

struct Instruction {
	uint32_t              op = 0;
	std::vector<uint32_t> words;
};

struct Function {
	std::string                     name;
	std::vector<Instruction>        body;
	std::map<uint32_t, uint32_t>    ops;
	std::vector<std::vector<uint32_t>> switches;
	std::vector<uint32_t>           switch_merges;
	std::vector<uint32_t>           merges;
};

std::map<uint32_t, uint32_t> g_constants;
uint32_t                     g_u64_type = 0;

std::vector<Function> Functions(const std::vector<uint32_t>& spirv) {
	g_constants.clear();
	for (size_t at = 5; at < spirv.size();) {
		const auto count = spirv[at] >> 16u;
		if (count == 0) break;
		if ((spirv[at] & 0xffffu) == 43u && count == 4u) g_constants[spirv[at + 2]] = spirv[at + 3];
		if ((spirv[at] & 0xffffu) == 21u && spirv[at + 2] == 64u && spirv[at + 3] == 0u) g_u64_type = spirv[at + 1];
		at += count;
	}
	std::map<uint32_t, std::string> names;
	std::vector<Function>           functions;
	Function*                       current = nullptr;
	for (size_t at = 5; at < spirv.size();) {
		const auto count = spirv[at] >> 16u;
		const auto op    = spirv[at] & 0xffffu;
		if (count == 0) break;
		if (op == 5) names[spirv[at + 1]] = reinterpret_cast<const char*>(&spirv[at + 2]);
		if (op == 54) {
			functions.push_back({names.contains(spirv[at + 2]) ? names[spirv[at + 2]] : std::string {}});
			current = &functions.back();
		} else if (op == 56) {
			current = nullptr;
		} else if (current != nullptr) {
			current->ops[op]++;
			current->body.push_back({op, std::vector<uint32_t>(spirv.begin() + static_cast<std::ptrdiff_t>(at + 1),
			                                                   spirv.begin() + static_cast<std::ptrdiff_t>(at + count))});
			if (op == 251) {
				current->switches.emplace_back(spirv.begin() + static_cast<std::ptrdiff_t>(at + 1),
				                               spirv.begin() + static_cast<std::ptrdiff_t>(at + count));
				current->switch_merges.push_back(current->merges.empty() ? 0u : current->merges.back());
			}
			if (op == 247) current->merges.push_back(spirv[at + 1]);
		}
		at += count;
	}
	return functions;
}

std::vector<uint32_t> Compile(std::span<const uint32_t> words, uint64_t hash) {
	std::fill(g_guest.begin(), g_guest.end(), 0u);
	g_guest[(InputBuffer - GuestRegion) / 4u]      = 0x500u;
	g_guest[(InputBuffer - GuestRegion) / 4u + 1u] = 0x31000000u | (20u << 12u) | 0xfacu;
	g_guest[(OutputBuffer - GuestRegion) / 4u]     = 0x800u;
	const std::array<uint32_t, 4> user_data {static_cast<uint32_t>(InputBuffer), static_cast<uint32_t>(InputBuffer >> 32u),
	                                         static_cast<uint32_t>(OutputBuffer), static_cast<uint32_t>(OutputBuffer >> 32u)};
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = hash;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = user_data;
	options.input_info.compute = &info;
	const std::vector<uint32_t> code(words.begin(), words.end());
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan       = IR::ExtractResourcePlan(translated.program);
	const IR::SrtRuntime       runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	if (!IR::MaterializeResources(plan, runtime, snapshot, specialization)) return {};
	return Recompiler::CompileProgram(std::move(translated), options, specialization, 0).spirv;
}

bool Valid(const std::vector<uint32_t>& spirv, std::string& message) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* text) {
		if (message.empty()) message = text;
	});
	spvtools::ValidatorOptions options;
	options.SetScalarBlockLayout(true);
	options.SetUniformBufferStandardLayout(true);
	return tools.Validate(spirv.data(), spirv.size(), options);
}

void CheckBdaLoad(const Function& function, const std::string& program) {
	const auto what = program + ": " + function.name;
	Check(function.merges.size() == 2u, what + " keeps only the use bit and the miss path as conditional blocks (" +
	                                        std::to_string(function.merges.size()) + ")");
	Check(function.ops.count(245) == 1u && function.ops.at(245) == 1u, what + " merges only the miss path value");
	Check(function.ops.count(251) == 0u, what + " has no switch");
	std::map<uint32_t, const Instruction*> defs;
	for (const auto& inst: function.body) {
		if (inst.words.size() >= 2u) defs[inst.words[1]] = &inst;
	}
	const auto def = [&](uint32_t id, uint32_t op) -> const Instruction* {
		const auto found = defs.find(id);
		return found != defs.end() && found->second->op == op ? found->second : nullptr;
	};
	uint32_t ready = 0;
	for (const auto& inst: function.body) {
		if (inst.op == 169u && inst.words[0] == g_u64_type && def(inst.words[4], 245u) != nullptr) ready = inst.words[2];
	}
	Check(ready != 0u, what + " chooses the mirror address or the miss path value on one condition");
	uint32_t marks = 0;
	for (size_t at = 0; at < function.body.size(); at++) {
		const auto& inst = function.body[at];
		if (inst.op != 241u) continue;
		marks++;
		const auto* chain = def(inst.words[2], 65u);
		const auto* add   = chain != nullptr && chain->words.size() == 5u ? def(chain->words[4], 128u) : nullptr;
		const Instruction* select = nullptr;
		for (size_t k = 2; add != nullptr && k < 4u && select == nullptr; k++) select = def(add->words[k], 169u);
		const bool polarity = select != nullptr && g_constants.contains(select->words[3]) && g_constants.contains(select->words[4]) &&
		                      g_constants[select->words[3]] == BufferCache::USE_BITMAP_OFFSET / 4u &&
		                      g_constants[select->words[4]] == BufferCache::FAULT_BITMAP_OFFSET / 4u;
		Check(polarity, what + " marks the use bit of a ready block and the fault bit of a missing one");
		Check(select != nullptr && select->words[2] == ready, what + " chooses the bitmap on the condition that chooses the mirror address");
		uint32_t label = 0;
		for (size_t back = at; back-- > 0 && label == 0;) {
			if (function.body[back].op == 248u) label = function.body[back].words[0];
		}
		const Instruction* branch = nullptr;
		for (const auto& candidate: function.body) {
			if (candidate.op == 250u && candidate.words[1] == label) branch = &candidate;
		}
		const auto* guard   = branch != nullptr ? def(branch->words[0], 169u) : nullptr;
		const bool  choosed = guard != nullptr && guard->words[2] == ready && def(guard->words[3], 170u) != nullptr &&
		                     def(guard->words[4], 167u) != nullptr;
		Check(choosed, what + " marks only when a ready block is not yet used or a missing block lies in the mirror");
	}
	Check(marks == 1u, what + " marks use and fault bits with one atomic (" + std::to_string(marks) + ")");
	Check(function.ops.count(227u) == 0u, what + " uses plain OpLoad instead of OpAtomicLoad for bitmap checks");
}

void CheckConversion(const Function& function, const std::string& program) {
	const auto what = program + ": " + function.name;
	Check(function.switches.size() == 1u, what + " has one switch");
	if (function.switches.size() != 1u) return;
	const auto& words   = function.switches.front();
	const auto  merge   = function.switch_merges.front();
	const auto  cases   = (words.size() - 2u) / 2u;
	uint32_t    to_merge = 0;
	std::set<uint32_t> blocks;
	for (size_t k = 2; k + 1 < words.size(); k += 2) {
		if (words[k + 1] == merge) to_merge++;
		else blocks.insert(words[k + 1]);
	}
	Check(words[1] == merge, what + " sends the default to the merge block");
	Check(cases >= 16u, what + " lists every conversion (" + std::to_string(cases) + ")");
	Check(to_merge == 3u, what + " sends the three conversions that keep the bits to the merge block (" + std::to_string(to_merge) + ")");
	Check(blocks.size() + to_merge + 1u == cases, what + " shares one block between the two small float widths");
}

void CheckCanonicalDeclarations() {
	const spvtools::SpirvTools tools(SPV_ENV_UNIVERSAL_1_4);
	const auto build = [&](bool call_helper, bool changed_helper) {
		std::string source = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %scratch
OpExecutionMode %main LocalSize 1 1 1
OpName %helper "helper"
OpName %scratch "scratch"
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
)";
		if (changed_helper) source += "%value = OpConstant %uint 23\n";
		source += R"(
%pointer = OpTypePointer Private %uint
%scratch = OpVariable %pointer Private
%helper = OpFunction %void None %fn
%helper_entry = OpLabel
)";
		if (changed_helper) source += "OpStore %scratch %value\n";
		source += R"(
OpReturn
OpFunctionEnd
%main = OpFunction %void None %fn
%entry = OpLabel
)";
		if (call_helper) source += "%call = OpFunctionCall %void %helper\n";
		source += "OpReturn\nOpFunctionEnd\n";
		std::vector<uint32_t> words;
		Check(tools.Assemble(source, &words), "assembled canonicalization fixture");
		Check(Recompiler::Spirv::Canonicalize(words), "canonicalized fixture");
		Check(tools.Validate(words), "validated canonical fixture");
		auto again = words;
		Check(Recompiler::Spirv::Canonicalize(again) && again == words, "canonicalization is idempotent");
		return words;
	};
	Check(build(false, false) == build(false, true), "helper and declarations disappear when unreachable");
	Check(build(true, false) != build(true, true), "a reachable helper edit changes the emitted bytes");
}

void Program(const char* program, std::span<const uint32_t> words, uint64_t hash, std::set<std::string> loads,
             bool conversion, const std::filesystem::path& output) {
	try {
		const auto spirv = Compile(words, hash);
		Check(!spirv.empty(), std::string(program) + ": compiled");
		if (spirv.empty()) return;
		std::string message;
		Check(Valid(spirv, message), std::string(program) + ": spirv-val: " + message);
		if (!output.empty()) {
			std::ofstream file(output / (std::to_string(hash) + ".spv"), std::ios::binary);
			file.write(reinterpret_cast<const char*>(spirv.data()), spirv.size() * sizeof(uint32_t));
			Check(static_cast<bool>(file), std::string(program) + ": wrote canonical SPIR-V");
		}
		bool converted           = false;
		bool component_converted = false;
		for (const auto& function: Functions(spirv)) {
			if (loads.erase(function.name) != 0u) CheckBdaLoad(function, program);
			if (function.name == "convert_buffer_component") {
				component_converted = true;
				CheckConversion(function, program);
			}
			if (function.name == "convert_indirect_buffer_format") {
				converted = true;
			}
		}
		for (const auto& missing: loads) Check(false, std::string(program) + ": emits " + missing);
		Check(converted == conversion, std::string(program) + (conversion ? ": emits" : ": does not emit") +
		                                   " convert_indirect_buffer_format");
		Check(component_converted == conversion, std::string(program) + (conversion ? ": emits" : ": does not emit") +
		                                             " convert_buffer_component");
	} catch (const std::exception& error) {
		Check(false, std::string(program) + ": " + error.what());
	}
}

}

int main(int argc, char** argv) {
	Common::SoftExitScope soft;
	if (argc > 2) return 2;
	const std::filesystem::path output = argc == 2 ? argv[1] : "";
	CheckCanonicalDeclarations();
	Program("formatted load through a V# read on the GPU", FormatLoadCode, 0xbda10001u, {"bda_load_u32_g"}, true, output);
	Program("coherent raw load through a V# read on the GPU", CoherentRawLoadCode, 0xbda10002u, {"bda_load_u32_coherent_g"}, false, output);
	Program("dword load by address", AddressLoadCode, 0xbda10003u, {}, false, output);
	Program("byte load by address", ByteAddressLoadCode, 0xbda10004u, {"bda_load_u32"}, false, output);
	Program("coherent byte load by address", CoherentByteAddressLoadCode, 0xbda10005u, {"bda_load_u32_coherent"}, false, output);
	if (g_failures != 0) {
		std::fprintf(stderr, "%d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("kyty_shim_bda_load_shapes: ok\n");
	return 0;
}
