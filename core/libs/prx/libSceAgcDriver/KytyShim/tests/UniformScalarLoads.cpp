#include "common/assert.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/passes/TableMode.h"
#include "graphics/shader/shaderCompiler.h"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <latch>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace IR         = Recompiler::IR;

constexpr uint32_t ShiftLane    = 0x34020082u;
constexpr uint32_t WaitAll      = 0xbf8c0000u;
constexpr uint32_t EndProgram   = 0xbf810000u;
constexpr uint32_t MoveS12ToV2  = 0x7e04020cu;
constexpr uint32_t AddV3ToV2    = 0x4a040702u;

constexpr std::array<uint32_t, 2> ScalarLoadDynamic {0xf4200304u, 0x04000000u};
constexpr std::array<uint32_t, 2> ScalarLoadImmediate {0xf4200304u, 0xfa000010u};
constexpr std::array<uint32_t, 2> VectorLoad {0xe0301000u, 0x80020301u};
constexpr std::array<uint32_t, 2> StoreRaw {0xe0701000u, 0x80010201u};

constexpr std::array<uint32_t, 31> TableLoopWords {
    0xf4080600u, 0xfa000100u, 0x7e080d00u, 0x060808f0u, 0x100808ffu, 0x3c800000u, 0x7e0a02f0u, 0x340c0084u,
    0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7e160280u, 0xbe830380u, 0xbf0a0203u, 0xbf84000du, 0x8f248503u,
    0xf40c0200u, 0x48000000u, 0xbf8cc07fu, 0xf09c0f08u, 0x00c20004u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u,
    0x3a14050au, 0x3a16070bu, 0x80038103u, 0xbf82fff1u, 0xe0781000u, 0x80010806u, 0xbf810000u,
};

constexpr std::array<uint32_t, 3> LoadCountFromSrt {0xf4000080u, 0xfa000200u, 0xbf8cc07fu};

constexpr size_t GuestBytes = 0x40000u;

alignas(4096) std::array<uint32_t, GuestBytes / 4u> g_guest {};

const uint64_t GuestRegion     = reinterpret_cast<uint64_t>(g_guest.data());
const uint64_t SrtAddress      = GuestRegion + 0x10000u;
const uint64_t ConstantAddress = GuestRegion + 0x18000u;
const uint64_t TextureA        = GuestRegion + 0x20000u;
const uint64_t TextureB        = GuestRegion + 0x20100u;
const uint64_t OutputAddress   = GuestRegion + 0x30000u;

constexpr uint32_t Format8888   = 56;
constexpr uint32_t Format32UInt = 20;
constexpr uint32_t SwizzleXyzw  = 0xfacu;

constexpr uint32_t SpirvOpDecorate           = 71u;
constexpr uint32_t SpirvOpVariable           = 59u;
constexpr uint32_t SpirvDecorationBinding    = 33u;
constexpr uint32_t SpirvStorageUniform       = 2u;
constexpr uint32_t SpirvStorageStorageBuffer = 12u;

int g_failures = 0;

std::vector<uint8_t> g_stored_plan;

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "FAILED: %s\n", what.c_str());
	g_failures++;
}

void Poke(uint64_t address, uint32_t value) {
	g_guest[(address - GuestRegion) / 4u] = value;
}

bool ReadMemory(void*, uint64_t address, std::span<uint32_t> values) {
	for (size_t index = 0; index < values.size(); ++index) {
		const auto at = address + index * 4u;
		values[index] = at >= GuestRegion && at + 4u <= GuestRegion + GuestBytes ? g_guest[(at - GuestRegion) / 4u] : 0u;
	}
	return true;
}

using Texture = std::array<uint32_t, 8>;

Texture MakeTexture(uint64_t address, uint32_t format) {
	const auto base = address >> 8u;
	return {static_cast<uint32_t>(base), static_cast<uint32_t>((base >> 32u) & 0xffu) | (format << 20u) | (3u << 30u),
	        15u, 0xfacu | (9u << 28u), 0u, 0u, 0u, 0u};
}

std::array<uint32_t, 4> MakeSharp(uint64_t address, uint32_t records, uint32_t format, uint32_t swizzle,
                                  uint32_t select) {
	return {static_cast<uint32_t>(address), static_cast<uint32_t>((address >> 32u) & 0xffffu), records,
	        swizzle | (format << 12u) | (1u << 24u) | (select << 28u)};
}

struct Compiled {
	bool                  ok    = false;
	bool                  valid = false;
	std::string           messages;
	IR::Bindings          bindings;
	std::vector<uint32_t> uniform_reads;
	std::vector<uint32_t> storage_only;
	uint32_t              indirect_typed_loads = 0;
	std::vector<uint32_t> spirv;
};

bool ValidateSpirv(std::span<const uint32_t> spirv, std::string& messages) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	spvtools::ValidatorOptions validator;
	validator.SetUniformBufferStandardLayout(true);
	validator.SetAllowOffsetTextureOperand(true);
	return tools.Validate(spirv.data(), spirv.size(), validator);
}

Compiled Compile(const std::vector<uint32_t>& code, const std::array<uint32_t, 16>& user_data, bool robust) {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	Recompiler::Spirv::Profile profile;
	profile.robust_buffer_access = robust;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	Recompiler::CompileOptions  options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x5c41u;
	options.dump_ir            = false;
	options.profile            = &profile;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	const auto source          = Recompiler::PrepareShaderSource(code, options);
	auto       translated      = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan            = IR::ExtractResourcePlan(translated.program);
	const IR::SrtRuntime       runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Compiled                   result;
	if (!IR::MaterializeResources(plan, runtime, snapshot, specialization)) return result;
	auto compiled   = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	result.ok       = !compiled.spirv.empty();
	result.bindings = compiled.program.bindings;
	for (const auto* block: compiled.program.blocks) {
		for (const auto& inst: *block) {
			if (IR::BufferAccessOf(inst.GetOpcode()) != IR::BufferAccess::Read) continue;
			const auto& mem = compiled.program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
			if (mem.kind == IR::ResourceKind::IndirectBuffer && mem.typed) ++result.indirect_typed_loads;
		}
	}
	for (const auto& buffer: compiled.program.info.buffers) {
		if (!buffer.live) continue;
		(buffer.uniform_index != UINT32_MAX ? result.uniform_reads : result.storage_only).push_back(buffer.descriptor_index);
	}
	result.valid = result.ok && ValidateSpirv(compiled.spirv, result.messages);
	result.spirv = std::move(compiled.spirv);
	return result;
}

uint32_t StorageClassOfBinding(std::span<const uint32_t> spirv, uint32_t binding) {
	uint32_t target = 0;
	for (size_t at = 5; at < spirv.size();) {
		const auto count  = spirv[at] >> 16u;
		const auto opcode = spirv[at] & 0xffffu;
		if (count == 0 || at + count > spirv.size()) return UINT32_MAX;
		if (opcode == SpirvOpDecorate && count == 4 && spirv[at + 2] == SpirvDecorationBinding &&
		    spirv[at + 3] == binding) {
			target = spirv[at + 1];
		}
		at += count;
	}
	if (target == 0) return UINT32_MAX;
	for (size_t at = 5; at < spirv.size();) {
		const auto count  = spirv[at] >> 16u;
		const auto opcode = spirv[at] & 0xffffu;
		if (opcode == SpirvOpVariable && count >= 4 && spirv[at + 2] == target) {
			return spirv[at + 3];
		}
		at += count;
	}
	return UINT32_MAX;
}

const uint32_t SrtBinding = IR::NativeBinding(ShaderType::Compute, IR::DescriptorBindingKind::FlattenedSrt);
const uint32_t UniformBinding =
    IR::NativeBinding(ShaderType::Compute, IR::DescriptorBindingKind::UniformBuffers);

uint32_t UniformCount(const Compiled& compiled) {
	return compiled.bindings.descriptor_counts[static_cast<size_t>(IR::DescriptorBindingKind::UniformBuffers)];
}

std::array<uint32_t, 16> ConstantUserData(uint32_t dynamic_offset) {
	std::fill(g_guest.begin(), g_guest.end(), 0u);
	for (uint32_t word = 0; word < 64u; ++word) Poke(ConstantAddress + word * 4u, 0x100u + word);
	std::array<uint32_t, 16> user_data {};
	user_data[2]           = dynamic_offset;
	const auto output      = MakeSharp(OutputAddress, 256u, Format32UInt, SwizzleXyzw, 3);
	const auto constants   = MakeSharp(ConstantAddress, 256u, Format32UInt, SwizzleXyzw, 3);
	std::copy(output.begin(), output.end(), user_data.begin() + 4);
	std::copy(constants.begin(), constants.end(), user_data.begin() + 8);
	return user_data;
}

void DynamicOffset(bool robust) {
	const std::string name = std::string("dynamic offset (") + (robust ? "robust" : "shader checks") + "): ";
	const std::vector<uint32_t> code {ScalarLoadDynamic[0], ScalarLoadDynamic[1], WaitAll, MoveS12ToV2, ShiftLane,
	                                  StoreRaw[0],          StoreRaw[1],          EndProgram};
	const auto compiled = Compile(code, ConstantUserData(0x20u), robust);
	Check(compiled.ok, name + "the shader compiles");
	if (!compiled.ok) return;
	Check(compiled.valid, name + "invalid SPIR-V: " + compiled.messages);
	Check(compiled.uniform_reads.size() == 1u && compiled.storage_only.size() == 1u,
	      name + "the buffer read by a scalar load with a register offset has a uniform view, the written one has none");
	Check(UniformCount(compiled) == 1u, name + "one uniform buffer descriptor");
	Check(StorageClassOfBinding(compiled.spirv, UniformBinding) == SpirvStorageUniform,
	      name + "the uniform view is declared in the Uniform storage class");
}

void VectorReadBuffer(bool robust) {
	const std::string name = std::string("buffer also read by a vector load (") + (robust ? "robust" : "shader checks") + "): ";
	const std::vector<uint32_t> code {ScalarLoadImmediate[0], ScalarLoadImmediate[1], ShiftLane,  VectorLoad[0],
	                                  VectorLoad[1],          WaitAll,                MoveS12ToV2, AddV3ToV2,
	                                  StoreRaw[0],            StoreRaw[1],            EndProgram};
	const auto compiled = Compile(code, ConstantUserData(0u), robust);
	Check(compiled.ok, name + "the shader compiles");
	if (!compiled.ok) return;
	Check(compiled.valid, name + "invalid SPIR-V: " + compiled.messages);
	Check(compiled.uniform_reads.empty() && UniformCount(compiled) == 0u,
	      name + "a buffer that vector loads also read keeps its storage binding for its scalar loads");
}

void TableRead(bool robust) {
	const std::string name = std::string("table read (") + (robust ? "robust" : "shader checks") + "): ";
	std::fill(g_guest.begin(), g_guest.end(), 0u);
	const std::array<Texture, 2> table {MakeTexture(TextureA, Format8888), MakeTexture(TextureB, Format8888)};
	for (uint32_t entry = 0; entry < table.size(); ++entry) {
		for (uint32_t word = 0; word < 8u; ++word) Poke(SrtAddress + entry * 32u + word * 4u, table[entry][word]);
	}
	const std::array<uint32_t, 4> sampler {0x12u, 0u, 0u, 0u};
	for (uint32_t word = 0; word < 4u; ++word) Poke(SrtAddress + 0x100u + word * 4u, sampler[word]);
	Poke(SrtAddress + 0x200u, static_cast<uint32_t>(table.size()));
	std::array<uint32_t, 16> user_data {};
	user_data[0] = static_cast<uint32_t>(SrtAddress);
	user_data[1] = static_cast<uint32_t>(SrtAddress >> 32u);
	user_data[4] = static_cast<uint32_t>(OutputAddress);
	user_data[5] = static_cast<uint32_t>(OutputAddress >> 32u);
	user_data[6] = 64u * 16u;
	user_data[7] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	std::vector<uint32_t> code(LoadCountFromSrt.begin(), LoadCountFromSrt.end());
	code.insert(code.end(), TableLoopWords.begin(), TableLoopWords.end());
	const auto compiled = Compile(code, user_data, robust);
	Check(compiled.ok, name + "the shader compiles");
	if (!compiled.ok) return;
	Check(compiled.valid, name + "invalid SPIR-V: " + compiled.messages);
	Check(!compiled.bindings.flattened_srt_uniform, name + "an SRT with a searched table stays a storage buffer");
	Check(StorageClassOfBinding(compiled.spirv, SrtBinding) == SpirvStorageStorageBuffer,
	      name + "the searched table keeps its StorageBuffer declaration");
	Check(compiled.bindings.flattened_srt_uniform_index != UINT32_MAX &&
	          compiled.bindings.flattened_srt_uniform_index < UniformCount(compiled),
	      name + "the constant slots of the flattened SRT get a uniform view");
	Check(StorageClassOfBinding(compiled.spirv, UniformBinding) == SpirvStorageUniform,
	      name + "the uniform view is declared in the Uniform storage class");
}

void RecordTableAlignedOffsets() {
	std::fill(g_guest.begin(), g_guest.end(), 0u);
	const uint64_t pointer_table = SrtAddress + 0x400u;
	const std::array<uint64_t, 2> records {ConstantAddress + 0x400u, ConstantAddress + 0x500u};
	const std::array<uint64_t, 2> elements {SrtAddress + 0x800u, SrtAddress + 0x900u};
	const std::array<Texture, 2> images {MakeTexture(TextureA, Format8888), MakeTexture(TextureB, Format8888)};
	std::array<uint32_t, 2> keys {};
	for (size_t row = 0; row < records.size(); ++row) {
		Poke(pointer_table + row * 16u, static_cast<uint32_t>(records[row]));
		Poke(pointer_table + row * 16u + 4u, static_cast<uint32_t>(records[row] >> 32u));
		const auto sharp = MakeSharp(elements[row], 32u, Format32UInt, SwizzleXyzw, 3u);
		keys[row] = sharp[0];
		for (size_t word = 0; word < sharp.size(); ++word) Poke(records[row] + word * 4u, sharp[word]);
		for (size_t word = 0; word < images[row].size(); ++word)
			Poke(elements[row] + word * 4u, images[row][word]);
	}
	std::array<uint32_t, 16> user_data {};
	const auto pointer_sharp = MakeSharp(pointer_table, 32u, Format32UInt, SwizzleXyzw, 3u);
	std::copy(pointer_sharp.begin(), pointer_sharp.end(), user_data.begin());
	user_data[12] = 1u;
	const std::vector<uint32_t> code {
	    0x7e040f00u, 0x7e180502u, 0x8f0d840cu, 0xf4240100u, 0x1a000000u, WaitAll, 0xb00e0003u,
	    0xf4080202u, 0x1c000001u, WaitAll, 0xf42c0404u, 0xfa000000u, WaitAll,
	    0x7e040280u, 0x7e060280u, 0xf0001108u, 0x00040402u, WaitAll,
	    0xf800180fu, 0x04040404u, EndProgram,
	};
	ShaderPixelInputInfo pixel {};
	pixel.ps_pos_x = true;
	pixel.target_output_mode[0] = 1;
	Recompiler::CompileOptions options;
	options.stage = ShaderType::Pixel;
	options.input_info.pixel = &pixel;
	options.user_data = std::vector<uint32_t>(16, 0u);
	const auto source = Recompiler::PrepareShaderSource(code, options);
	auto translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan = IR::ExtractResourcePlan(translated.program);
	const IR::DescriptorSource::IndirectDescriptor* indirect = nullptr;
	for (const auto& descriptor: plan.descriptor_sources) {
		if (!descriptor.indirect_descriptor || !descriptor.indirect_descriptor->pointer_table ||
		    !descriptor.indirect_descriptor->pointer_table->buffer) continue;
		indirect = &*descriptor.indirect_descriptor;
		break;
	}
	Check(indirect != nullptr, "the image is planned through a scalar record table");
	if (indirect == nullptr) return;
	Check(indirect->pointer_table->offset == 0u && indirect->pointer_table->element_offset == 0u &&
	          indirect->table_stride == 16u,
	      "a register offset of three and encoded offset of one select the first aligned record word");
	const IR::SrtRuntime runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
	IR::ResourceSnapshot snapshot;
	IR::ResourceSpecialization specialization;
	const bool materialized = IR::MaterializeResources(plan, runtime, snapshot, specialization);
	Check(materialized, "both scalar record table rows materialize");
	if (!materialized) return;
	for (const auto& image: images) {
		const bool found = std::any_of(snapshot.images.begin(), snapshot.images.end(),
		    [&](const IR::DescriptorValue& descriptor) {
			return descriptor.dword_count == image.size() &&
			       std::equal(image.begin(), image.end(), descriptor.dwords.begin());
		    });
		Check(found, "the scalar record table contains each image descriptor");
	}
	Check(!specialization.images.empty(), "the scalar record table has an image specialization");
	if (specialization.images.empty()) return;
	const size_t mapping_offset = specialization.images[0].indirect_mapping_offset;
	const bool mapped = mapping_offset <= snapshot.flattened_srt.size() &&
	                    snapshot.flattened_srt.size() - mapping_offset >= 5u &&
	                    snapshot.flattened_srt[mapping_offset] == 2u;
	Check(mapped, "the scalar record table has two distinct rows");
	if (mapped) {
		for (const auto key: keys) {
			const bool found = snapshot.flattened_srt[mapping_offset + 1u] == key ||
			                   snapshot.flattened_srt[mapping_offset + 3u] == key;
			Check(found, "the scalar record table maps each record V# key");
		}
	}
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	std::string messages;
	Check(!compiled.spirv.empty() && ValidateSpirv(compiled.spirv, messages),
	      "pixel shader with a scalar record table: " + messages);
}

void IndirectTypedLoad() {
	const std::vector<uint32_t> code {
	    0xd760000cu, 0x00000500u, 0x870c810cu, 0x8f0c840cu, 0xf4280304u, 0x18000000u, WaitAll,
	    0xe8eb1000u, 0x80030200u, WaitAll, 0xe0781000u, 0x80010200u, EndProgram,
	};
	auto user_data = ConstantUserData(1u);
	for (uint32_t entry = 0; entry < 2u; ++entry) {
		const auto sharp = MakeSharp(SrtAddress + 256u * entry, 256u, Format32UInt, 0u, 3u);
		for (size_t word = 0; word < sharp.size(); ++word)
			Poke(ConstantAddress + 16u * entry + 4u * word, sharp[word]);
	}
	const auto compiled = Compile(code, user_data, true);
	Check(compiled.ok && compiled.valid, "typed load from a GPU-selected buffer: " + compiled.messages);
	Check(compiled.indirect_typed_loads == 1u, "the typed load keeps its GPU-selected V#");
}

const IR::Inst* ReadLaneSource(IR::Value value) {
	const auto* inst = value.Resolve().TryInstruction();
	if (inst == nullptr) return nullptr;
	switch (inst->GetOpcode()) {
		case IR::ValueOpcode::ReadLane: return inst;
		case IR::ValueOpcode::IAdd32:
		case IR::ValueOpcode::ShiftLeftLogical32:
		case IR::ValueOpcode::IEqual32:
		case IR::ValueOpcode::LogicalAnd:
			if (const auto* lane = ReadLaneSource(inst->Arg(0))) return lane;
			return ReadLaneSource(inst->Arg(1));
		default: return nullptr;
	}
}

enum class RecordIndex { UserData, IndependentAlignment, FirstLane, Waterfall, CombinedOffsets, OverlappingOffsets };

void RuntimeOffsetDescriptors(RecordIndex index) {
	const bool independent_alignment = index == RecordIndex::IndependentAlignment;
	const bool overlap = index == RecordIndex::OverlappingOffsets;
	const bool combined = index == RecordIndex::CombinedOffsets || overlap;
	const bool waterfall = index == RecordIndex::Waterfall || combined;
	const bool wave_record = index != RecordIndex::UserData && !independent_alignment;
	const uint32_t sampler_field = independent_alignment ? 3u : combined ? (overlap ? 1u : 5u) : waterfall ? 128u : 8u;
	const uint32_t image_field = independent_alignment ? 7u : combined ? (overlap ? 2u : 1u) : waterfall ? 64u : 0u;
	std::vector<uint32_t> code;
	uint32_t loop_start = 0;
	if (waterfall) {
		constexpr std::array<uint32_t, 6> LaneParityAndSaveExec {
		    0xd7650002u, 0x000100c1u, 0xd7660002u, 0x000204c1u, 0x36040481u, 0xbea0047eu,
		};
		constexpr std::array<uint32_t, 6> SelectMatchingLanes {
		    0xbe8e147eu, 0xd760000cu, 0x00001d02u, 0xd4c2001cu, 0x0002040cu, 0xbe9e241cu,
		};
		code.assign(LaneParityAndSaveExec.begin(), LaneParityAndSaveExec.end());
		loop_start = static_cast<uint32_t>(code.size());
		code.insert(code.end(), SelectMatchingLanes.begin(), SelectMatchingLanes.end());
	} else if (wave_record) {
		constexpr uint32_t ConvertPositionX = 0x7e040f00u;
		constexpr uint32_t ReadFirstLaneS12 = 0x7e180502u;
		code = {ConvertPositionX, ReadFirstLaneS12};
	}
	code.push_back(waterfall ? 0x98eb0d0cu : 0x936bb00cu);
	if (independent_alignment) code.push_back(0x806b816bu);
	code.insert(code.end(), {
	    0xf4201a84u, 0xd6000000u | sampler_field,
	    0xf4201ac4u, 0xd6000000u | image_field, WaitAll, 0x8f6a846au, 0x8f6b856bu, 0xf4280600u,
	    0xd4000000u, 0xf42c0402u, 0xd6000000u, WaitAll, 0xf0800109u, 0x00c40400u, WaitAll,
	});
	if (waterfall) {
		const auto back = loop_start - static_cast<uint32_t>(code.size() + 2u);
		code.insert(code.end(), {0x89fe1e7eu, 0xbf890000u | (back & 0xffffu), 0xbefe0420u});
	}
	code.insert(code.end(), {0xf8000801u, 0x00000004u, EndProgram});
	const uint64_t sampler_table = SrtAddress;
	const uint64_t image_table   = SrtAddress + 0x100u;
	constexpr std::array<std::array<uint32_t, 4>, 2> samplers {{
	    {0x12u, 0x1000u, 0u, 0u}, {0x24u, 0x2000u, 0x100u, 0x40000000u},
	}};
	const std::array images {MakeTexture(TextureA, Format32UInt), MakeTexture(TextureB, Format32UInt)};
	for (size_t i = 0; i < images.size(); ++i) {
		for (size_t w = 0; w < samplers[i].size(); ++w) {
			Poke(sampler_table + sizeof(samplers[i]) * i + 4u * w, samplers[i][w]);
		}
		for (size_t w = 0; w < images[i].size(); ++w) {
			Poke(image_table + sizeof(images[i]) * i + 4u * w, images[i][w]);
		}
	}
	std::array<uint32_t, 16> user_data {};
	ShaderPixelInputInfo     pixel {};
	pixel.ps_pos_x              = true;
	pixel.ps_pos_y              = true;
	pixel.target_output_mode[0] = 1;
	Recompiler::CompileOptions options;
	options.stage            = ShaderType::Pixel;
	options.dump_ir          = false;
	options.input_info.pixel = &pixel;
	options.user_data        = user_data;
	const auto source = Recompiler::PrepareShaderSource(code, options);
	auto translated   = Recompiler::TranslateProgram(source.decoded, options);
	auto plan = IR::ExtractResourcePlan(translated.program);
	IR::ResourcePlan twin;
	{
		IR::EncodeFailure failure;
		std::vector<uint8_t> bytes;
		if (!IR::SaveResourcePlan(plan, bytes, failure) || !IR::LoadResourcePlan(bytes, twin)) {
			Check(false, "the plan survives a shader cache round trip");
			return;
		}
		Check(!twin.srt_plan_complete || !twin.resource_tracking_complete ||
		          (twin.srt_code == nullptr && twin.srt_deferred != nullptr),
		      "a plan read from the shader cache compiles its walker only when it is used");
		if (index == RecordIndex::UserData) g_stored_plan = bytes;
	}
	if (waterfall) std::swap(plan, twin);
	const auto counts_before = IR::ReadSrtWalkerCounts();
	const auto bind_table = [&](size_t reg, uint64_t address, uint32_t bytes) {
		const auto sharp = MakeSharp(address, bytes, Format32UInt, SwizzleXyzw, 3);
		std::copy(sharp.begin(), sharp.end(), user_data.begin() + reg);
	};
	bind_table(0, sampler_table, sizeof(samplers));
	bind_table(4, image_table, sizeof(images));
	bind_table(8, ConstantAddress, independent_alignment ? 56u : combined ? 32u : waterfall ? 160u : 96u);
	if (waterfall) user_data[13] = combined ? 3u : 5u;
	const IR::SrtRuntime runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
	IR::ResourceSpecialization specialization;
	for (uint32_t record = 0; record < 2u; ++record) {
		if (combined) {
			const auto address = ConstantAddress + record * 16u;
			Poke(address, overlap ? record : 0u);
			Poke(address + 4u, overlap ? 7u : record);
			Poke(address + 8u, 7u);
		} else {
			const auto address = ConstantAddress + (waterfall ? 4u + record * 16u : record * 48u);
			if (waterfall) Poke(address - 4u + sampler_field, 7u);
			Poke(address + (independent_alignment ? 4u : image_field), 1u - record);
			Poke(address + (independent_alignment ? 0u : sampler_field), record);
		}
	}
	IR::ResourceSnapshot snapshot;
	for (uint32_t record = 0; record < 2u; ++record) {
		if (!wave_record) user_data[12] = record;
		if ((!wave_record || record == 0u) &&
		    !IR::MaterializeResources(plan, runtime, snapshot, specialization)) {
			Check(false, "runtime table descriptors materialize");
			return;
		}
		Check(plan.srt_deferred == nullptr || plan.srt_code != nullptr,
		      "a deferred walker is compiled by its first use");
		if (!wave_record || record == 0u) {
			IR::ResourceSnapshot twin_snapshot;
			IR::ResourceSpecialization twin_specialization;
			const bool twin_ok = IR::MaterializeResources(twin, runtime, twin_snapshot, twin_specialization);
			bool same = twin_ok && twin_snapshot.flattened_srt == snapshot.flattened_srt &&
			            twin_snapshot.images.size() == snapshot.images.size() &&
			            twin_snapshot.samplers.size() == snapshot.samplers.size();
			for (size_t i = 0; same && i < snapshot.images.size(); ++i) {
				same = twin_snapshot.images[i].dwords == snapshot.images[i].dwords;
			}
			for (size_t i = 0; same && i < snapshot.samplers.size(); ++i) {
				same = twin_snapshot.samplers[i].dword_count == snapshot.samplers[i].dword_count &&
				       twin_snapshot.samplers[i].dwords == snapshot.samplers[i].dwords;
			}
			Check(same, "a deferred walker materializes the same resources as one compiled at once");
		}
		const auto sampler = record;
		const auto image = overlap ? record : combined ? 0u : 1u - record;
		auto selected_image = snapshot.images.at(0);
		uint32_t selected_sampler = 0;
		if (wave_record) {
			const auto& table = *snapshot.image_tables.at(specialization.images.at(0).table);
			selected_image = table.slots.at(table.mapping.at(1u + image));
			const auto offset = specialization.samplers.at(0).indirect_mapping_offset;
			const auto& mapping = snapshot.flattened_srt;
			const bool sampler_keys =
			    mapping.at(offset) == 2u && mapping.at(offset + 1u + sampler * 2u) == sampler;
			Check(sampler_keys, "both record keys occur in the sampler mapping");
			if (combined && !sampler_keys) return;
			selected_sampler = mapping.at(offset + 2u + sampler * 2u);
		}
		Check(selected_image.dwords == images[image], "the sample uses the selected texture");
		const auto& selected = snapshot.samplers.at(selected_sampler);
		Check(selected.dword_count == samplers[sampler].size() &&
		          std::equal(samplers[sampler].begin(), samplers[sampler].end(), selected.dwords.begin()),
		      "the sample uses the selected sampler");
	}
	const auto counts_after = IR::ReadSrtWalkerCounts();
	Check(counts_after.first_use == counts_before.first_use + 1u,
	      "the deferred walker of one plan is compiled once at its first use");
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	if (wave_record) {
		bool independent_keys = false;
		for (const auto* block: compiled.program.blocks) {
			for (const auto& inst: *block) {
				if (inst.GetOpcode() != IR::ValueOpcode::ImageSampleRaw) continue;
				const auto* selected_lane = waterfall ? ReadLaneSource(inst.Arg(inst.NumArgs() - 1u)) : nullptr;
				const auto record_offset = [&](size_t operand) {
					const auto* handle = inst.Arg(operand).ResolveInstruction();
					const auto* key    = handle->Arg(0).Resolve().TryInstruction();
					if (key == nullptr || key->GetOpcode() != IR::ValueOpcode::ReadConstBuffer) return UINT32_MAX;
					if (waterfall && (selected_lane == nullptr || ReadLaneSource(key->Arg(1)) != selected_lane))
						return UINT32_MAX;
					return compiled.program.memory_info.at(key->Flags<IR::MemoryFlags>().index).offset;
				};
				independent_keys = record_offset(0) == image_field && record_offset(1) == sampler_field;
			}
		}
		Check(independent_keys, "the emitted sample selects its image and sampler from their respective record fields");
	}
	std::string messages;
	const bool valid = !compiled.spirv.empty() && ValidateSpirv(compiled.spirv, messages);
	Check(valid, "pixel shader with runtime table descriptors: " + messages);
}

std::vector<std::unique_ptr<IR::ResourcePlan>> StoredPlans(size_t count) {
	std::vector<std::unique_ptr<IR::ResourcePlan>> plans;
	for (size_t i = 0; i < count; ++i) {
		auto plan = std::make_unique<IR::ResourcePlan>();
		if (!IR::LoadResourcePlan(g_stored_plan, *plan) || plan->srt_deferred == nullptr) {
			Check(false, "a stored plan defers its walker");
			return {};
		}
		plans.push_back(std::move(plan));
	}
	return plans;
}

void DeferredWalkerFromManyThreads() {
	auto plans = StoredPlans(1);
	if (plans.empty()) return;
	const auto& plan   = *plans.front();
	const auto  before = IR::ReadSrtWalkerCounts();
	constexpr size_t Threads = 8;
	std::latch start(Threads);
	std::vector<std::jthread> threads;
	for (size_t i = 0; i < Threads; ++i) {
		threads.emplace_back([&] {
			start.arrive_and_wait();
			IR::ReadySrtWalker(plan);
		});
	}
	threads.clear();
	const auto after = IR::ReadSrtWalkerCounts();
	Check(plan.srt_code != nullptr, "a walker readied by many threads is compiled");
	Check(after.first_use == before.first_use + 1u, "a walker readied by many threads is compiled once");
}

void DeferredWalkerThinPath() {
	IR::ResourcePlan immediate;
	immediate.resource_tracking_complete = true;
	immediate.srt_plan_complete          = true;
	IR::EncodeFailure failure;
	std::vector<uint8_t> bytes;
	IR::ResourcePlan plan;
	if (!IR::SaveResourcePlan(immediate, bytes, failure) || !IR::LoadResourcePlan(bytes, plan)) {
		Check(false, "a register-only plan survives a shader cache round trip");
		return;
	}
	IR::CompileSrtWalker(immediate);
	Check(plan.srt_code == nullptr && plan.srt_deferred != nullptr, "a register-only stored plan defers its walker");
	const std::array<uint32_t, 2> words {4, 7};
	for (size_t count = 0; count <= words.size(); ++count) {
		const std::span<const uint32_t> user_data(words.data(), count);
		const IR::SrtRuntime runtime {.user_data = user_data};
		IR::ResourceSnapshot immediate_snapshot;
		IR::ResourceSnapshot snapshot;
		IR::ResourceSpecialization immediate_live;
		IR::ResourceSpecialization live;
		const bool expected = IR::MaterializeGenericGraphics(immediate, runtime, immediate_snapshot, immediate_live, {});
		const bool got      = IR::MaterializeGenericGraphics(plan, runtime, snapshot, live, {});
		Check(plan.srt_code != nullptr && plan.srt_user_data == immediate.srt_user_data,
		      "the register-only path readies the deferred walker before it reads its register count");
		Check(got == expected && (!got || std::ranges::equal(snapshot.user_data, immediate_snapshot.user_data)),
		      "a register-only stage with a deferred walker answers like one compiled at once");
	}
}

std::atomic<uint32_t> g_placed_threads {0};

void CountPlacedThread() {
	g_placed_threads.fetch_add(1);
}

void DeferredWalkerWarmer() {
	constexpr size_t Count = 256;
	{
		auto plans = StoredPlans(Count);
		if (plans.empty()) return;
		std::vector<const IR::ResourcePlan*> queued;
		for (const auto& plan: plans) queued.push_back(plan.get());
		const auto before = IR::ReadSrtWalkerCounts();
		g_placed_threads  = 0;
		auto warmer       = std::make_unique<IR::SrtWalkerWarmer>(queued, 4, CountPlacedThread);
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
		while (IR::ReadSrtWalkerCounts().ahead_ns == before.ahead_ns && std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		warmer.reset();
		const auto after = IR::ReadSrtWalkerCounts();
		Check(g_placed_threads == 4u, "each warmer thread is placed before it compiles");
		Check(after.queued == before.queued + Count && after.ahead == before.ahead + Count &&
		          after.first_use == before.first_use && after.ahead_ns > before.ahead_ns,
		      "the warmer compiles every queued walker ahead and records its time");
		Check(std::ranges::all_of(plans, [](const auto& plan) { return plan->srt_code != nullptr; }),
		      "every warmed plan has its walker");
	}
	{
		auto plans = StoredPlans(Count);
		if (plans.empty()) return;
		std::vector<const IR::ResourcePlan*> queued;
		for (const auto& plan: plans) queued.push_back(plan.get());
		const auto before = IR::ReadSrtWalkerCounts();
		auto warmer       = std::make_unique<IR::SrtWalkerWarmer>(queued, 4, nullptr);
		for (size_t i = Count; i-- > Count / 2;) IR::ReadySrtWalker(*plans[i]);
		warmer.reset();
		const auto stopped = IR::ReadSrtWalkerCounts();
		for (const auto& plan: plans) IR::ReadySrtWalker(*plan);
		const auto after = IR::ReadSrtWalkerCounts();
		Check(stopped.ahead == after.ahead, "a stopped warmer compiles nothing after its destruction");
		Check((after.ahead - before.ahead) + (after.first_use - before.first_use) == Count,
		      "each walker is compiled once, ahead or at its first use");
		Check(std::ranges::all_of(plans, [](const auto& plan) { return plan->srt_code != nullptr; }),
		      "every plan has its walker after the warmer stops");
	}
}

void TableModeAndLdsBranchlessLoads() {
	const auto count_op = [](std::span<const uint32_t> spirv, uint32_t opcode) {
		uint32_t count = 0;
		for (size_t i = 5; i < spirv.size();) {
			const uint32_t wc = spirv[i] >> 16u;
			const uint32_t op = spirv[i] & 0xffffu;
			if (wc == 0 || i + wc > spirv.size()) break;
			if (op == opcode) ++count;
			i += wc;
		}
		return count;
	};
	constexpr uint32_t OpConvertUToPtr     = 120u;
	constexpr uint32_t OpSelect            = 169u;
	constexpr uint32_t OpUGreaterThanEqual = 174u;
	constexpr uint32_t OpPhi               = 245u;
	constexpr uint32_t OpSelectionMerge    = 247u;
	constexpr uint32_t OpBranchConditional = 250u;

	const auto compile_vs_table = [&](const std::vector<uint32_t>& code, uint64_t hash) {
		std::array<uint32_t, 16> user_data {};
		const auto               buf = MakeSharp(ConstantAddress, 64u, Format32UInt, SwizzleXyzw, 0u);
		std::copy_n(buf.begin(), 4u, user_data.begin());
		ShaderVertexInputInfo vs_info {};
		vs_info.logical_stage = ShaderType::Vertex;
		vs_info.wave_size     = 64;
		Recompiler::Spirv::Profile profile {};
		profile.robust_buffer_access = true;
		profile.select_guarded_loads = false;
		const std::vector<uint32_t> plan_ud(16, 0u);
		Recompiler::CompileOptions  opts;
		opts.stage              = ShaderType::Vertex;
		opts.wave_size          = 64;
		opts.host_subgroup_size = 64;
		opts.user_data_base     = 8;
		opts.shader_hash        = hash;
		opts.dump_ir            = false;
		opts.profile            = &profile;
		opts.user_data          = plan_ud;
		opts.input_info.vertex  = &vs_info;
		opts.table_mode         = true;
		const auto source       = Recompiler::PrepareShaderSource(code, opts);
		auto       translated   = Recompiler::TranslateProgram(source.decoded, opts);
		const auto plan         = IR::ExtractResourcePlan(translated.program);
		const IR::SrtRuntime       runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
		IR::ResourceSnapshot       snapshot;
		IR::ResourceSpecialization spec;
		Check(IR::MaterializeResources(plan, runtime, snapshot, spec), "table_mode MaterializeResources failed");
		return Recompiler::CompileProgram(std::move(translated), opts, spec, 0);
	};

	const std::vector<uint32_t> ro_vs {
	    0xf4280304u, 0xfa000000u,
	    0xbf8c0000u,
	    0x7e00020cu,
	    0xe03c1000u, 0x80020000u,
	    0xbf8c0000u,
	    0x4a00020du,
	    0x4a02040eu,
	    0x4a04060fu,
	    0xf80008cfu, 0x03020100u,
	    0xbf810000u,
	};
	const auto ro = compile_vs_table(ro_vs, 0x7ab1e001ull);
	std::string ro_msg;
	Check(!ro.spirv.empty() && ro.table_refusal.empty() && ValidateSpirv(ro.spirv, ro_msg),
	      "ro table_mode SPIR-V invalid: " + ro.table_refusal + " " + ro_msg);
	Check(count_op(ro.spirv, OpSelectionMerge) == 0u && count_op(ro.spirv, OpBranchConditional) == 0u &&
	          count_op(ro.spirv, OpPhi) == 0u,
	      "ro table_mode loads emitted branch diamonds (br=" +
	          std::to_string(count_op(ro.spirv, OpBranchConditional)) + ")");
	Check(count_op(ro.spirv, OpUGreaterThanEqual) == 0u, "ro table_mode emitted dead zero-prefix overflow guard");
	Check(count_op(ro.spirv, OpSelect) >= 8u, "ro table_mode loads missing speculative selects");
	Check(count_op(ro.spirv, OpConvertUToPtr) <= 6u,
	      "ro table_mode failed to cache OpConvertUToPtr (got " +
	          std::to_string(count_op(ro.spirv, OpConvertUToPtr)) + ")");

	const std::vector<uint32_t> rw_vs {
	    0xf4200304u, 0xfa000000u,
	    0xbf8c0000u,
	    0x7e00020cu,
	    0xe0301000u, 0x80020100u,
	    0xbf8c0000u,
	    0xe0701004u, 0x80020100u,
	    0xbf8c0000u,
	    0xf80008cfu, 0x01010101u,
	    0xbf810000u,
	};
	const auto rw = compile_vs_table(rw_vs, 0x7ab1e002ull);
	std::string rw_msg;
	Check(!rw.spirv.empty() && rw.table_refusal.empty() && ValidateSpirv(rw.spirv, rw_msg),
	      "rw table_mode SPIR-V invalid: " + rw.table_refusal + " " + rw_msg);
	Check(count_op(rw.spirv, OpBranchConditional) >= 2u && count_op(rw.spirv, OpPhi) >= 1u,
	      "written table_mode buffer must keep branch guard on load and store (br=" +
	          std::to_string(count_op(rw.spirv, OpBranchConditional)) +
	          " phi=" + std::to_string(count_op(rw.spirv, OpPhi)) +
	          " sel=" + std::to_string(count_op(rw.spirv, OpSelect)) +
	          " written=" + std::to_string(!rw.program.info.buffers.empty() && rw.program.info.buffers[0].written) + ")");

	const std::vector<uint32_t> lds_cs {
	    0x7e000280u,
	    0xd8d80000u, 0x01000000u,
	    0xdbf80000u, 0x02000000u,
	    0xbf8c0000u,
	    0x4a040401u,
	    0xe0701000u, 0x80000200u,
	    0xbf810000u,
	};
	std::array<uint32_t, 16> cs_user_data {};
	const auto               out_buf = MakeSharp(OutputAddress, 64u, Format32UInt, SwizzleXyzw, 0u);
	std::copy_n(out_buf.begin(), 4u, cs_user_data.begin());
	ShaderComputeInputInfo cs_info {};
	cs_info.wave_size          = 32;
	cs_info.host_subgroup_size = 32;
	cs_info.threads_num[0]     = 32;
	cs_info.threads_num[1]     = 1;
	cs_info.threads_num[2]     = 1;
	cs_info.thread_ids_num     = 1;
	cs_info.lds_size_dwords    = 256;
	Recompiler::Spirv::Profile cs_profile {};
	cs_profile.robust_buffer_access = true;
	cs_profile.select_guarded_loads = false;
	const std::vector<uint32_t> cs_plan_ud(16, 0u);
	Recompiler::CompileOptions  cs_opts;
	cs_opts.stage              = ShaderType::Compute;
	cs_opts.wave_size          = 32;
	cs_opts.host_subgroup_size = 32;
	cs_opts.shader_hash        = 0x1d5b001ull;
	cs_opts.dump_ir            = false;
	cs_opts.profile            = &cs_profile;
	cs_opts.user_data          = cs_plan_ud;
	cs_opts.input_info.compute = &cs_info;
	const auto cs_src          = Recompiler::PrepareShaderSource(lds_cs, cs_opts);
	auto       cs_translated   = Recompiler::TranslateProgram(cs_src.decoded, cs_opts);
	const auto cs_plan         = IR::ExtractResourcePlan(cs_translated.program);
	const IR::SrtRuntime       cs_runtime {.user_data = cs_user_data, .read_specialization_memory = ReadMemory};
	IR::ResourceSnapshot       cs_snap;
	IR::ResourceSpecialization cs_spec;
	Check(IR::MaterializeResources(cs_plan, cs_runtime, cs_snap, cs_spec), "lds MaterializeResources failed");
	const auto  lds = Recompiler::CompileProgram(std::move(cs_translated), cs_opts, cs_spec, 0);
	std::string lds_msg;
	Check(!lds.spirv.empty() && ValidateSpirv(lds.spirv, lds_msg), "lds branchless SPIR-V invalid: " + lds_msg);
	Check(count_op(lds.spirv, OpBranchConditional) <= 3u,
	      "workgroup LDS loads emitted inner bounds-check branches (br=" +
	          std::to_string(count_op(lds.spirv, OpBranchConditional)) + ")");
	Check(count_op(lds.spirv, OpSelect) >= 5u,
	      "workgroup LDS loads missing branchless clamped selects (sel=" +
	          std::to_string(count_op(lds.spirv, OpSelect)) + ")");
}

}

int main() {
	Common::SoftExitScope soft;
	IR::ConfigureRecompiler();
	TableModeAndLdsBranchlessLoads();
	RuntimeOffsetDescriptors(RecordIndex::UserData);
	RuntimeOffsetDescriptors(RecordIndex::IndependentAlignment);
	RuntimeOffsetDescriptors(RecordIndex::FirstLane);
	try {
		RecordTableAlignedOffsets();
		RuntimeOffsetDescriptors(RecordIndex::Waterfall);
		RuntimeOffsetDescriptors(RecordIndex::CombinedOffsets);
		RuntimeOffsetDescriptors(RecordIndex::OverlappingOffsets);
	} catch (const Common::SoftExitError& error) {
		Check(false, error.what());
	}
	try {
		IndirectTypedLoad();
	} catch (const Common::SoftExitError& error) {
		Check(false, error.what());
	}
	try {
		DeferredWalkerFromManyThreads();
		DeferredWalkerThinPath();
		DeferredWalkerWarmer();
	} catch (const Common::SoftExitError& error) {
		Check(false, error.what());
	}
	for (const bool robust: {true, false}) {
		DynamicOffset(robust);
		VectorReadBuffer(robust);
		TableRead(robust);
	}
	if (g_failures != 0) {
		std::fprintf(stderr, "%d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("kyty_shim_uniform_scalar_loads: ok\n");
	return 0;
}
