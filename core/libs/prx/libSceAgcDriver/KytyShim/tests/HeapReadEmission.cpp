#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvForwarding.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderCompiler.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace IR         = Recompiler::IR;

constexpr std::array<uint32_t, 31> LoopWords {
    0xf4080600u, 0xfa000100u, 0x7e080d00u, 0x060808f0u, 0x100808ffu, 0x3c800000u, 0x7e0a02f0u, 0x340c0084u,
    0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7e160280u, 0xbe830380u, 0xbf0a0203u, 0xbf84000du, 0x8f248503u,
    0xf40c0200u, 0x48000000u, 0xbf8cc07fu, 0xf09c0f08u, 0x00c20004u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u,
    0x3a14050au, 0x3a16070bu, 0x80038103u, 0xbf82fff1u, 0xe0781000u, 0x80010806u, 0xbf810000u,
};
constexpr size_t GuestBytes = 0x40000u;
alignas(4096) std::array<uint32_t, GuestBytes / sizeof(uint32_t)> g_guest {};

const uint64_t GuestRegion  = reinterpret_cast<uint64_t>(g_guest.data());
const uint64_t TableAddress = GuestRegion + 0x10000u;
const uint64_t TextureA     = GuestRegion + 0x20000u;
const uint64_t TextureB     = GuestRegion + 0x20100u;
const uint64_t HeapSlots    = GuestRegion + 0x38000u;
const uint64_t SamplerAddress = GuestRegion + 0x3f000u;

constexpr uint32_t Format8888     = 56;
constexpr uint32_t Format8888UInt = 60;
constexpr uint32_t Format32UInt   = 20;
const char*        g_name         = "kyty_shim_heap_read_emission";

int g_failures = 0;

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED %s\n", g_name, what.c_str());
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

struct Heap final: IR::ImageHeapSource {
	std::array<IR::DescriptorValue, 1> kinds;
	std::vector<uint32_t>              fixed_kinds;
	uint64_t                           count   = 0;
	bool                               table   = false;
	bool                               bounded = false;
	int                                asked   = 0;

	bool Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& result) override {
		++asked;
		fixed_kinds.assign(request.fixed_kinds.begin(), request.fixed_kinds.end());
		count   = request.count;
		table   = request.table;
		bounded = request.bounded;
		if (request.table || request.fixed_kinds.empty() || request.count == 0u) return false;
		result = {.slots = HeapSlots, .slot_count = 17, .kinds = kinds};
		return true;
	}
};

struct Compiled {
	std::vector<uint32_t> spirv;
	bool                  heap = false;
};

Compiled Compile(uint32_t host_subgroup) {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = host_subgroup;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code(LoopWords.begin(), LoopWords.end());
	Recompiler::CompileOptions  options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x4ea0u + host_subgroup;
	options.dump_ir            = false;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	Compiled result;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1 || plan.info.buffers.empty()) {
		Check(false, "the fixture has one image and a buffer");
		return result;
	}
	auto& indirect = plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	if (!indirect) {
		Check(false, "the fixture image is read through a descriptor table");
		return result;
	}
	indirect->table_source = plan.info.buffers.front().source;
	indirect->table_array  = true;
	indirect->table_mask   = 0x7fu;
	indirect->table_offset = 0;
	translated.program.descriptor_sources = plan.descriptor_sources;

	const auto a = MakeTexture(TextureA, Format8888);
	const auto b = MakeTexture(TextureB, Format8888);
	g_guest.fill(0u);
	for (uint32_t i = 0; i < a.size(); ++i) {
		Poke(TableAddress + i * 4u, a[i]);
		Poke(TableAddress + 32u + i * 4u, b[i]);
	}
	std::array<uint32_t, 16> user {};
	user[0] = user[4] = static_cast<uint32_t>(TableAddress);
	user[1] = user[5] = static_cast<uint32_t>(TableAddress >> 32u);
	user[2]           = 3;
	user[6]           = 96;
	user[7]           = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	Heap heap;
	heap.kinds[0].dword_count = 8;
	std::copy(a.begin(), a.end(), heap.kinds[0].dwords.begin());
	const IR::SrtRuntime       runtime {.user_data = user, .read_specialization_memory = ReadMemory, .image_heap = &heap};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	if (!IR::MaterializeResources(plan, runtime, snapshot, specialization)) {
		Check(false, "the fixture materializes on the image heap");
		return result;
	}
	Check(heap.asked == 1 && !heap.table && heap.count == 3u && heap.fixed_kinds == IR::GenericHeapKinds(plan.info.images.front()),
	      "the table of three textures is handed to the heap once, with the fixed typed kinds");
	result.heap  = std::ranges::any_of(specialization.images, [](const auto& image) { return image.heap; });
	result.spirv = Recompiler::CompileProgram(std::move(translated), options, specialization, 0).spirv;
	return result;
}

std::vector<uint32_t> CompileGenericHeap() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code(LoopWords.begin(), LoopWords.end());
	Recompiler::CompileOptions  options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x4eb0u;
	options.dump_ir            = false;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	options.generic_graphics   = true;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1 || plan.info.buffers.empty() ||
	    !plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor) {
		Check(false, "the generic fixture has one image read through a descriptor table");
		return {};
	}
	auto& indirect        = plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	indirect->table_source = plan.info.buffers.front().source;
	indirect->table_scalar = true;
	indirect->table_array  = false;
	indirect->table_maximum = 2u;
	plan.info.images.front().dimension = Recompiler::Decoder::ImageDimension::Dim2DArray;
	translated.program.descriptor_sources = plan.descriptor_sources;
	IR::ResourceSpecialization shape;
	plan.stage = ShaderType::Pixel;
	const char* reason = nullptr;
	const bool  accepted = IR::GenericGraphicsShape(plan, shape, &reason);
	plan.stage = ShaderType::Compute;
	Check(accepted, std::string("the generic form of a scalar table image is accepted: ") + (reason ? reason : ""));
	if (!accepted) return {};
	const auto children = std::ranges::count_if(shape.images, [](const auto& image) {
		return image.heap && image.indirect_root == 0u;
	});
	Check(children == 7, "the 2D array heap root carries six fixed kinds");
	return Recompiler::CompileProgram(std::move(translated), options, shape, 0).spirv;
}

struct GenericTable {
	std::vector<uint32_t> spirv;
	bool                  heap          = false;
	bool                  bound         = false;
	uint32_t              slot_count    = 0;
	bool                  fixed_offsets = false;
};

GenericTable CompileGenericTable(uint32_t entries) {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code(LoopWords.begin(), LoopWords.end());
	Recompiler::CompileOptions  options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x4ec0u + entries;
	options.dump_ir            = false;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	options.generic_graphics   = true;
	GenericTable result;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1 || plan.info.buffers.empty() ||
	    !plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor) {
		Check(false, "the generic table fixture has one image read through a descriptor table");
		return result;
	}
	auto& indirect         = plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	indirect->table_source = plan.info.buffers.front().source;
	indirect->table_array  = true;
	indirect->table_scalar = false;
	indirect->table_mask   = 0x7ffffffu << 5u;
	indirect->table_offset = 0;
	translated.program.descriptor_sources = plan.descriptor_sources;
	plan.stage = ShaderType::Pixel;
	IR::ResourceSpecialization shape;
	const char* reason = nullptr;
	const bool  accepted = IR::GenericGraphicsShape(plan, shape, &reason);
	Check(accepted, std::string("the generic form of a table image is accepted: ") + (reason ? reason : ""));
	if (!accepted) return result;
	result.heap = shape.images.size() == 2u && shape.images[0].heap && shape.images[1].heap &&
	              shape.images[1].indirect_root == 0u && shape.images[0].table_capacity == 0u &&
	              shape.images[1].numeric_class == Prospero::TextureNumericClass::Float;

	g_guest.fill(0u);
	for (uint32_t entry = 0; entry < entries; ++entry) {
		auto texture = MakeTexture(TextureA + entry * 0x100u, entry % 7u == 3u ? Format8888UInt : Format8888);
		if (entry % 5u == 4u) texture[3] = 0xfacu | (11u << 28u);
		for (uint32_t i = 0; i < texture.size(); ++i) Poke(TableAddress + entry * 32u + i * 4u, texture[i]);
	}
	std::array<uint32_t, 16> user {};
	user[0] = user[4] = static_cast<uint32_t>(TableAddress);
	user[1] = user[5] = static_cast<uint32_t>(TableAddress >> 32u);
	user[2]           = entries;
	user[6]           = entries * 32u;
	user[7]           = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	const IR::SrtRuntime       runtime {.user_data = user, .read_specialization_memory = ReadMemory};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization live;
	result.bound = IR::MaterializeGenericGraphics(plan, runtime, snapshot, live, shape);
	const auto offset = shape.images[0].indirect_mapping_offset;
	if (result.bound && offset < snapshot.flattened_srt.size()) {
		result.slot_count    = snapshot.flattened_srt[offset];
		result.fixed_offsets = live.images.size() == 2u && live.images[0] == shape.images[0] && live.images[1] == shape.images[1];
	}
	plan.stage   = ShaderType::Compute;
	result.spirv = Recompiler::CompileProgram(std::move(translated), options, shape, 0).spirv;
	return result;
}

std::vector<uint32_t> PixelTableCode(Recompiler::Decoder::ImageDimension dimension) {
	const uint32_t dim = dimension == Recompiler::Decoder::ImageDimension::Dim1D   ? 0u
	                     : dimension == Recompiler::Decoder::ImageDimension::Dim3D ? 2u
	                                                                              : 1u;
	return {0xd7650008u, 0x000100c1u, 0xd7660008u, 0x000210c1u, 0x7e0402f0u, 0x7e0602f0u, 0x7e0802f0u, 0xf4080704u,
	        0xfa000000u, 0xbe8c047eu, 0x7e080508u, 0xd4c2000au, 0x00021004u, 0xbe8e240au, 0x8f058504u, 0xf42c0500u,
	        0x0a000000u, 0xbf8cc07fu, 0xf0800f00u | (dim << 3u), 0x00e50402u, 0xbf8c3f70u, 0x7e180304u, 0x7e1a0305u,
	        0x7e1c0306u, 0x7e1e0307u, 0x89fe0e7eu, 0xbf89ffefu, 0xbefe040cu, 0xf800180fu, 0x0f0e0d0cu, 0xbf810000u};
}

struct PixelTable {
	bool                  array      = false;
	bool                  dimension  = false;
	bool                  heap       = false;
	bool                  bound      = false;
	uint32_t              slot_count = 0;
	std::vector<uint32_t> spirv;
};

PixelTable CompilePixelTable(Recompiler::Decoder::ImageDimension dimension, uint32_t entries) {
	ShaderPixelInputInfo pixel {};
	pixel.target_output_mode[0] = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const auto                  code = PixelTableCode(dimension);
	Recompiler::CompileOptions  options;
	options.stage            = ShaderType::Pixel;
	options.dump_ir          = false;
	options.user_data        = plan_user_data;
	options.input_info.pixel = &pixel;
	options.shader_hash      = 0x7ab0u + static_cast<uint32_t>(dimension);
	options.generic_graphics = true;
	PixelTable result;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1u) {
		Check(false, "the pixel table fixture reads one image");
		return result;
	}
	const auto& indirect = plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	result.array         = indirect && indirect->table_array;
	result.dimension     = plan.info.images.front().dimension == dimension;
	IR::ResourceSpecialization shape;
	if (!IR::GenericGraphicsShape(plan, shape)) {
		Check(false, "the generic form of a pixel stage reading an unbounded table is accepted");
		return result;
	}
	result.heap = shape.images.size() == 2u && shape.images[0].heap && shape.images[1].heap &&
	              shape.images[0].table_capacity == 0u && shape.images[1].dimension == dimension;

	g_guest.fill(0u);
	const uint32_t type = dimension == Recompiler::Decoder::ImageDimension::Dim1D   ? 8u
	                      : dimension == Recompiler::Decoder::ImageDimension::Dim3D ? 10u
	                                                                               : 9u;
	for (uint32_t entry = 0; entry < entries; ++entry) {
		auto texture = MakeTexture(TextureA + entry * 0x100u, entry % 7u == 3u ? Format8888UInt : Format8888);
		texture[3]   = 0xfacu | ((entry % 5u == 4u ? 11u : type) << 28u);
		for (uint32_t i = 0; i < texture.size(); ++i) Poke(TableAddress + entry * 32u + i * 4u, texture[i]);
	}
	constexpr std::array<uint32_t, 4> sampler {0x0u, 0x1000u, 0u, 0u};
	for (uint32_t i = 0; i < sampler.size(); ++i) Poke(SamplerAddress + i * 4u, sampler[i]);
	std::array<uint32_t, 16> user {};
	user[0] = static_cast<uint32_t>(TableAddress);
	user[1] = static_cast<uint32_t>(TableAddress >> 32u);
	user[2] = entries * 32u;
	user[3] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	user[8] = static_cast<uint32_t>(SamplerAddress);
	user[9] = static_cast<uint32_t>(SamplerAddress >> 32u);
	const IR::SrtRuntime       runtime {.user_data = user, .read_specialization_memory = ReadMemory};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization live;
	result.bound = IR::MaterializeGenericGraphics(plan, runtime, snapshot, live, shape);
	const auto offset = shape.images[0].indirect_mapping_offset;
	if (result.bound && offset < snapshot.flattened_srt.size()) result.slot_count = snapshot.flattened_srt[offset];
	result.spirv = Recompiler::CompileProgram(std::move(translated), options, shape, 0).spirv;
	return result;
}

constexpr uint32_t FormatSrgb8888 = 130;
const uint64_t     NullSlotsAddress = GuestRegion + 0x3e000u;

struct RecordingHeap final: IR::ImageHeapSource {
	std::array<IR::DescriptorValue, 1> kinds;
	bool                               no_kind = false;
	std::vector<bool>                  skips;
	uint32_t                           nulls = 0;

	bool Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& result) override {
		if (!request.table || request.root == nullptr) return false;
		skips.push_back(request.root->skip_degamma);
		result = {.slots      = HeapSlots,
		          .slot_count = static_cast<uint32_t>(request.size / 4u),
		          .kinds      = no_kind ? std::span<const IR::DescriptorValue> {} : std::span<const IR::DescriptorValue>(kinds)};
		return true;
	}
	bool NullSlots(IR::ImageHeapView& result) override {
		++nulls;
		result = {.slots = NullSlotsAddress, .slot_count = 1u};
		return true;
	}
};

struct PixelTablePlan {
	IR::ResourcePlan           plan;
	IR::ResourceSpecialization shape;
	bool                       ok = false;
};

PixelTablePlan MakePixelTablePlan() {
	ShaderPixelInputInfo pixel {};
	pixel.target_output_mode[0] = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const auto                  code = PixelTableCode(Recompiler::Decoder::ImageDimension::Dim2D);
	Recompiler::CompileOptions  options;
	options.stage            = ShaderType::Pixel;
	options.dump_ir          = false;
	options.user_data        = plan_user_data;
	options.input_info.pixel = &pixel;
	options.shader_hash      = 0x7ac0u;
	options.generic_graphics = true;
	PixelTablePlan result;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	result.plan           = IR::ExtractResourcePlan(translated.program);
	result.ok = result.plan.info.images.size() == 1u && result.plan.info.samplers.size() == 1u &&
	            std::ranges::any_of(result.plan.info.sampled_pairs,
	                                [](const auto& pair) { return pair.image == 0u && pair.sampler == 0u; }) &&
	            IR::GenericGraphicsShape(result.plan, result.shape) && result.shape.images.size() == 2u &&
	            result.shape.images[0].heap;
	return result;
}

std::array<uint32_t, 16> WritePixelTable(uint32_t entries, uint32_t format, uint32_t sampler_word0, bool null_slots = false) {
	g_guest.fill(0u);
	for (uint32_t entry = 0; entry < entries && !null_slots; ++entry) {
		auto texture = MakeTexture(TextureA + entry * 0x100u, format);
		texture[3]   = 0xfacu | (9u << 28u);
		for (uint32_t i = 0; i < texture.size(); ++i) Poke(TableAddress + entry * 32u + i * 4u, texture[i]);
	}
	const std::array<uint32_t, 4> sampler {sampler_word0, 0x1000u, 0u, 0u};
	for (uint32_t i = 0; i < sampler.size(); ++i) Poke(SamplerAddress + i * 4u, sampler[i]);
	std::array<uint32_t, 16> user {};
	user[0] = static_cast<uint32_t>(TableAddress);
	user[1] = static_cast<uint32_t>(TableAddress >> 32u);
	user[2] = entries * 32u;
	user[3] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	user[8] = static_cast<uint32_t>(SamplerAddress);
	user[9] = static_cast<uint32_t>(SamplerAddress >> 32u);
	return user;
}

IR::DescriptorValue Descriptor(const Texture& words) {
	IR::DescriptorValue value {.dword_count = 8u};
	std::copy(words.begin(), words.end(), value.dwords.begin());
	return value;
}

bool HeapWordsAt(const IR::ResourceSnapshot& snapshot, uint32_t offset, uint32_t slot_count, uint64_t slots) {
	return offset + 3u <= snapshot.flattened_srt.size() && snapshot.flattened_srt[offset] == slot_count &&
	       snapshot.flattened_srt[offset + 1u] == static_cast<uint32_t>(slots) &&
	       snapshot.flattened_srt[offset + 2u] == static_cast<uint32_t>(slots >> 32u);
}

void CheckTableDegamma() {
	constexpr uint32_t entries = 6u;
	const auto         fixture = MakePixelTablePlan();
	Check(fixture.ok, "table degamma: the pixel fixture samples one table image with one sampler through the heap form");
	if (!fixture.ok) return;
	RecordingHeap heap;
	heap.kinds[0] = Descriptor(MakeTexture(TextureA, FormatSrgb8888));
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization live;
	const auto offset = fixture.shape.images[0].indirect_mapping_offset;
	const auto draw   = [&](uint32_t sampler_word0) {
		const auto user = WritePixelTable(entries, FormatSrgb8888, sampler_word0);
		const IR::SrtRuntime runtime {.user_data = user, .read_specialization_memory = ReadMemory, .image_heap = &heap};
		const auto before = heap.skips.size();
		const bool bound  = IR::MaterializeGenericGraphics(fixture.plan, runtime, snapshot, live, fixture.shape);
		return std::pair {bound && heap.skips.size() == before + 1u && live.images.size() == 2u &&
		                      live.images[0] == fixture.shape.images[0] &&
		                      HeapWordsAt(snapshot, offset, entries * 8u, HeapSlots),
		                  heap.skips.empty() ? false : static_cast<bool>(heap.skips.back())};
	};
	const auto first  = draw(1u << 31u);
	const auto second = draw(0u);
	const auto third  = draw(1u << 31u);
	Check(first.first && second.first && third.first,
	      "table degamma: each draw acquires the sRGB table once and writes its heap words at the offset fixed by the form");
	Check(first.second, "table degamma: the first draw of the program uses the degamma skip of its own sampler");
	Check(!second.second, "table degamma: a draw whose sampler clears the degamma skip does not reuse the previous draw's");
	Check(third.second, "table degamma: a draw whose sampler sets the degamma skip again does not reuse the previous draw's");
	std::printf("%s: table degamma: skip %d, %d, %d over three draws of one program\n", g_name, first.second ? 1 : 0,
	            second.second ? 1 : 0, third.second ? 1 : 0);
}

void CheckTablePlaceholder() {
	const auto fixture = MakePixelTablePlan();
	Check(fixture.ok, "table placeholder: the pixel fixture samples one table image through the heap form");
	if (!fixture.ok) return;
	const auto offset = fixture.shape.images[0].indirect_mapping_offset;
	const auto bind   = [&](RecordingHeap* heap, const std::array<uint32_t, 16>& user, IR::ResourceSnapshot& snapshot) {
		const IR::SrtRuntime runtime {.user_data = user, .read_specialization_memory = ReadMemory, .image_heap = heap};
		IR::ResourceSpecialization live;
		return IR::MaterializeGenericGraphics(fixture.plan, runtime, snapshot, live, fixture.shape) &&
		       live.images.size() == 2u && live.images[0] == fixture.shape.images[0];
	};
	{
		RecordingHeap        heap;
		IR::ResourceSnapshot snapshot;
		heap.no_kind = true;
		Check(bind(&heap, WritePixelTable(4u, Format8888, 0u, true), snapshot) && HeapWordsAt(snapshot, offset, 32u, HeapSlots),
		      "table placeholder: a table of null slots binds the generic form with no float kind");
	}
	{
		RecordingHeap        heap;
		IR::ResourceSnapshot snapshot;
		heap.no_kind = true;
		Check(bind(&heap, WritePixelTable(4u, Format8888UInt, 0u), snapshot) && HeapWordsAt(snapshot, offset, 32u, HeapSlots),
		      "table placeholder: a table without a float slot binds the generic form with no float kind");
	}
	{
		RecordingHeap        heap;
		IR::ResourceSnapshot snapshot;
		Check(bind(&heap, WritePixelTable(0u, Format8888, 0u), snapshot) && heap.nulls == 1u && heap.skips.empty() &&
		          HeapWordsAt(snapshot, offset, 1u, NullSlotsAddress),
		      "table placeholder: an empty table binds the generic form on the null heap slots");
	}
	{
		IR::ResourceSnapshot snapshot;
		Check(bind(nullptr, WritePixelTable(4u, Format8888UInt, 0u), snapshot),
		      "table placeholder: without the heap, a table without a float slot binds the generic form");
	}
	std::printf("%s: table placeholder: null, integer-only and empty tables bind the generic form\n", g_name);
}

std::string ValidationMessages(const std::vector<uint32_t>& spirv, bool& valid) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	spvtools::ValidatorOptions validator;
	validator.SetUniformBufferStandardLayout(true);
	validator.SetScalarBlockLayout(true);
	valid = tools.Validate(spirv.data(), spirv.size(), validator);
	return messages;
}

size_t LargeImageArrays(const std::vector<uint32_t>& spirv);

void CheckPixelTable(Recompiler::Decoder::ImageDimension dimension, const char* what) {
	constexpr uint32_t entries = 300u;
	const auto         table   = CompilePixelTable(dimension, entries);
	const std::string  label   = std::string("pixel table ") + what;
	Check(table.array && table.dimension, label + ": the waterfall over an unbounded key reads a table array");
	Check(table.heap, label + ": the generic form reads the table through one float heap view, without a capacity");
	Check(table.bound && table.slot_count == entries * 8u,
	      label + ": a live table of 300 slots of mixed kinds is served through the heap, its slot count read at run time");
	Check(!table.spirv.empty(), label + ": the program compiles");
	if (table.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(table.spirv, valid);
	Check(valid, label + ": the module validates: " + messages);
	Check(LargeImageArrays(table.spirv) == 0u, label + ": no descriptor array is sized for a table");
	std::printf("%s: %s: %u heap slots, %zu words\n", g_name, label.c_str(), table.slot_count, table.spirv.size());
}

struct Instruction {
	uint32_t                  op = 0;
	std::span<const uint32_t> words;
};

std::vector<Instruction> Parse(const std::vector<uint32_t>& spirv) {
	std::vector<Instruction> instructions;
	for (size_t at = 5; at < spirv.size();) {
		const auto count = spirv[at] >> 16u;
		if (count == 0u || at + count > spirv.size()) break;
		instructions.push_back({spirv[at] & 0xffffu, std::span(spirv).subspan(at, count)});
		at += count;
	}
	return instructions;
}

std::vector<Instruction> Parse(const std::vector<uint32_t>&&) = delete;

struct ServingHeap final: IR::ImageHeapSource {
	std::array<IR::DescriptorValue, 1> kinds;

	bool Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& result) override {
		result = {.slots = HeapSlots, .slot_count = static_cast<uint32_t>(request.size / 4u), .kinds = kinds};
		return true;
	}
};

void CheckPixelTableLod() {
	constexpr uint32_t   entries = 6u;
	ShaderPixelInputInfo pixel {};
	pixel.target_output_mode[0] = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	auto                        code   = PixelTableCode(Recompiler::Decoder::ImageDimension::Dim2D);
	const auto                  sample = std::ranges::find(code, 0xf0800f08u);
	Check(sample != code.end(), "pixel table lod: the fixture samples the table image");
	if (sample == code.end()) return;
	*sample = 0xf1800308u;
	Recompiler::CompileOptions options;
	options.stage            = ShaderType::Pixel;
	options.dump_ir          = false;
	options.user_data        = plan_user_data;
	options.input_info.pixel = &pixel;
	options.shader_hash      = 0x7ad0u;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan       = IR::ExtractResourcePlan(translated.program);
	Check(plan.info.images.size() == 1u, "pixel table lod: the fixture queries one image");
	if (plan.info.images.size() != 1u) return;
	ServingHeap heap;
	heap.kinds[0] = Descriptor(MakeTexture(TextureA, Format8888));
	const auto user = WritePixelTable(entries, Format8888, 0u);
	const IR::SrtRuntime       runtime {.user_data = user, .read_specialization_memory = ReadMemory, .image_heap = &heap};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "pixel table lod: the specialized form materializes");
	if (specialization.images.empty()) return;
	const auto& root = specialization.images.front();
	Check(root.heap && root.indirect_root == 0u && root.indirect_mapping_offset != IR::RuntimeImageBank,
	      "pixel table lod: the specialized form reads the table through the image heap");
	const auto spirv = Recompiler::CompileProgram(std::move(translated), options, specialization, 0).spirv;
	Check(!spirv.empty(), "pixel table lod: the program compiles");
	if (spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(spirv, valid);
	Check(valid, "pixel table lod: the module validates: " + messages);
	const auto instructions = Parse(spirv);
	Check(std::ranges::any_of(instructions, [](const auto& inst) { return inst.op == spv::OpImageQueryLod; }),
	      "pixel table lod: the level of detail is queried on the heap image");
}

void CheckModule(const Compiled& compiled, const char* what) {
	const std::string label = what;
	Check(compiled.heap, label + ": the image is read through the heap");
	Check(!compiled.spirv.empty(), label + ": the program compiles");
	if (compiled.spirv.empty()) return;
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	Check(tools.Validate(compiled.spirv), label + ": the module validates: " + messages);
	const auto                   instructions = Parse(compiled.spirv);
	std::map<uint32_t, uint32_t> sets, bindings;
	for (const auto& inst: instructions) {
		if (inst.op != spv::OpDecorate || inst.words.size() < 4u) continue;
		if (inst.words[2] == spv::DecorationDescriptorSet) sets[inst.words[1]] = inst.words[3];
		if (inst.words[2] == spv::DecorationBinding) bindings[inst.words[1]] = inst.words[3];
	}
	uint32_t reads = 0;
	for (const auto& [id, set]: sets) {
		if (set == IR::ImageHeapSet && bindings[id] == IR::ImageHeapReadsBinding) reads = id;
	}
	Check(reads != 0u, label + ": the heap read bitmap is declared at the heap set, binding 1");
	std::vector<uint32_t> chains;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpAccessChain && inst.words.size() > 3u && inst.words[3] == reads) chains.push_back(inst.words[2]);
	}
	size_t atomics = 0, size = 0, elects = 0, broadcasts = 0, heap_loads = 0;
	for (size_t at = 0; at < instructions.size(); ++at) {
		const auto& inst = instructions[at];
		elects += inst.op == spv::OpGroupNonUniformElect;
		broadcasts += inst.op == spv::OpGroupNonUniformBroadcastFirst;
		if (inst.op != spv::OpAtomicOr || std::ranges::find(chains, inst.words[3]) == chains.end()) continue;
		++atomics;
		auto first = at;
		while (first > 0 && !(instructions[first].op == spv::OpAccessChain && instructions[first].words[3] == reads)) --first;
		size = at - first + 7u;
	}
	for (const auto& inst: instructions) {
		heap_loads += inst.op == spv::OpLoad && inst.words.size() > 4u &&
		              (inst.words[4] & spv::MemoryAccessAlignedMask) != 0u && inst.words.size() == 6u;
	}
	Check(atomics != 0u, label + ": every heap access ORs its slot bit into the bitmap");
	Check(elects >= atomics && broadcasts >= atomics, label + ": the bit is set once per subgroup after a vote");
	std::printf("%s: %s: %zu heap read marks, %zu SPIR-V instructions each (element mask, address, load, test, vote, OR, merges), %zu words\n",
	            g_name, what, atomics, size, compiled.spirv.size());
	(void)heap_loads;
}

void CheckGenericHeap(const std::vector<uint32_t>& spirv) {
	Check(!spirv.empty(), "generic heap: the program compiles");
	if (spirv.empty()) return;
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	Check(tools.Validate(spirv), "generic heap: the module validates: " + messages);
	const auto                   instructions = Parse(spirv);
	std::map<uint32_t, uint32_t> ints;
	size_t                       uint_images = 0, sint_images = 0, float_images = 0, three_way = 0, six_way = 0;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpTypeInt && inst.words.size() == 4u) ints[inst.words[1]] = inst.words[3];
	}
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpTypeImage && inst.words.size() > 3u) {
			const auto sampled = ints.find(inst.words[2]);
			if (sampled == ints.end()) ++float_images;
			else if (sampled->second == 0u) ++uint_images;
			else ++sint_images;
		}
		if (inst.op == spv::OpSwitch) {
			const auto cases = (inst.words.size() - 3u) / 2u;
			if (cases == 3u) ++three_way;
			if (cases >= 5u) ++six_way;
		}
	}
	Check(float_images != 0u && uint_images != 0u && sint_images != 0u,
	      "generic heap: float, uint and sint heap images are declared for the fixed kinds");
	Check(three_way != 0u && six_way == 0u, "generic heap: the access folds the six fixed kinds into three numeric pairs");
	std::printf("%s: generic heap: %zu float, %zu uint and %zu sint image types, %zu three-way and %zu six-way switches, %zu words\n",
	            g_name, float_images, uint_images, sint_images, three_way, six_way, spirv.size());
}

void CheckBoundedTableDrops() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code(LoopWords.begin(), LoopWords.end());
	Recompiler::CompileOptions  options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x4ec0u;
	options.dump_ir            = false;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1 || plan.info.buffers.empty() ||
	    !plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor) {
		Check(false, "bounded table drops: the fixture has one image read through a descriptor table");
		return;
	}
	auto& indirect         = plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	indirect->table_source  = plan.info.buffers.front().source;
	indirect->table_scalar  = true;
	indirect->table_array   = false;
	indirect->table_maximum = 3u;
	auto& root     = plan.info.images.front();
	root.dimension = Recompiler::Decoder::ImageDimension::Dim2DArray;

	const auto typed = [](uint64_t address, Prospero::ImageType type) {
		auto words = MakeTexture(address, Format8888);
		words[3]   = 0xfacu | (static_cast<uint32_t>(type) << 28u);
		IR::DescriptorValue value {.dword_count = 8u};
		std::copy(words.begin(), words.end(), value.dwords.begin());
		return value;
	};
	const std::array<IR::DescriptorValue, 4> entries {
	    typed(TextureA, Prospero::ImageType::kColor2DArray), typed(TextureB, Prospero::ImageType::kColor2D),
	    typed(TextureB + 0x100u, Prospero::ImageType::kColor3D), typed(TextureA + 0x100u, Prospero::ImageType::kCube)};
	const std::array<bool, 4> dropped {false, true, true, false};
	g_guest.fill(0u);
	for (uint32_t entry = 0; entry < entries.size(); ++entry) {
		for (uint32_t i = 0; i < 8u; ++i) Poke(TableAddress + entry * 32u + i * 4u, entries[entry].dwords[i]);
	}
	std::array<uint32_t, 16> user {};
	user[0] = user[4] = static_cast<uint32_t>(TableAddress);
	user[1] = user[5] = static_cast<uint32_t>(TableAddress >> 32u);
	user[2] = user[6] = static_cast<uint32_t>(entries.size() * 32u);
	user[3] = user[7] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	Heap heap;
	const IR::SrtRuntime       runtime {.user_data = user, .read_specialization_memory = ReadMemory, .image_heap = &heap};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	if (!IR::MaterializeResources(plan, runtime, snapshot, specialization)) {
		Check(false, "bounded table drops: the bounded table materializes on the image heap");
		return;
	}
	Check(heap.asked == 1 && !heap.table && heap.bounded && heap.count != 0u && heap.fixed_kinds == IR::GenericHeapKinds(root),
	      "bounded table drops: the table is handed to the heap once, bounded, with the fixed typed kinds");
	Check(!specialization.images.empty() && specialization.images.front().heap &&
	          specialization.images.front().table_capacity == 0u,
	      "bounded table drops: the image is read through the heap, without a table capacity");
	const auto children = std::span(snapshot.images).subspan(plan.info.images.size());
	const auto mapping  = specialization.images.empty() ? UINT32_MAX : specialization.images.front().indirect_mapping_offset;
	Check(mapping != UINT32_MAX && mapping + 3u <= snapshot.flattened_srt.size() &&
	          snapshot.flattened_srt[mapping + 1u] == static_cast<uint32_t>(HeapSlots) &&
	          snapshot.flattened_srt[mapping + 2u] == static_cast<uint32_t>(HeapSlots >> 32u),
	      "bounded table drops: the dispatch data carries the heap slots");
	for (uint32_t entry = 0; entry < entries.size(); ++entry) {
		const auto label = "bounded table drops: entry " + std::to_string(entry);
		Check(std::ranges::find(children, entries[entry]) == children.end(), label + ": no table entry is copied into the module");
		Check(IR::BoundedTableDropsImage(root, entries[entry]) == dropped[entry],
		      label + (dropped[entry] ? ": the heap reads a texture of another dimension as null"
		                              : ": the heap keeps a texture of the root dimension"));
	}
	IR::DescriptorValue null {.dword_count = 8u};
	Check(IR::BoundedTableDropsImage(root, null), "bounded table drops: a null descriptor is dropped");
	auto packed = entries[0];
	packed.dwords[1] = (packed.dwords[1] & ~(0x1ffu << 20u)) | (static_cast<uint32_t>(Prospero::BufferFormat::k11_11_10UNorm) << 20u);
	Check(!IR::BoundedTableDropsImage(root, packed),
	      "bounded table drops: a texture the heap cannot type but the exact form renders is not dropped");
	std::printf("%s: bounded table drops: %zu fixed kinds for %zu entries, %llu slots requested\n", g_name, children.size(),
	            entries.size(), static_cast<unsigned long long>(heap.count));
}

size_t LargeImageArrays(const std::vector<uint32_t>& spirv) {
	const auto                   instructions = Parse(spirv);
	std::map<uint32_t, uint32_t> constants;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpConstant && inst.words.size() == 4u) constants[inst.words[2]] = inst.words[3];
	}
	size_t arrays = 0;
	for (const auto& inst: instructions) {
		if (inst.op != spv::OpTypeArray || inst.words.size() != 4u) continue;
		const auto length = constants.find(inst.words[3]);
		arrays += length != constants.end() && length->second >= 256u && length->second < IR::ImageHeapCapacity;
	}
	return arrays;
}

void CheckGenericTable(const GenericTable& table, uint32_t entries) {
	const auto label = "generic table of " + std::to_string(entries) + " entries";
	Check(table.heap, label + ": the generic form reads the table through one float heap view, without a capacity");
	Check(table.bound, label + ": the live table of mixed kinds is served by the generic form");
	Check(table.slot_count == entries * 8u && table.fixed_offsets,
	      label + ": the heap slots of the live table are read at run time at the offset fixed by the form");
	Check(!table.spirv.empty(), label + ": the program compiles");
	if (table.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(table.spirv, valid);
	Check(valid, label + ": the module validates: " + messages);
	Check(LargeImageArrays(table.spirv) == 0u, label + ": no descriptor array is sized for a table");
	std::printf("%s: %s: %u heap slots, %zu words\n", g_name, label.c_str(), table.slot_count, table.spirv.size());
}

std::string ReadSpirvString(std::span<const uint32_t> words) {
	std::string text;
	for (const uint32_t word: words) {
		for (uint32_t byte = 0; byte < 4u; ++byte) {
			const char ch = static_cast<char>((word >> (byte * 8u)) & 0xffu);
			if (ch == '\0') return text;
			text.push_back(ch);
		}
	}
	return text;
}

void CheckLiveFormattedComputeDecoder() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code {0x34020082u, 0xe00c1000u, 0x80000201u, 0xbf8c0000u,
	                                  0xe0701000u, 0x80010201u, 0xbf810000u};
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x51a0u;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan       = IR::ExtractResourcePlan(translated.program);
	std::array<uint32_t, 16> user {};
	user[0] = static_cast<uint32_t>(TextureA);
	user[1] = static_cast<uint32_t>(TextureA >> 32u) & 0xffffu;
	user[2] = 512u;
	user[3] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	user[4] = static_cast<uint32_t>(TextureB);
	user[5] = static_cast<uint32_t>(TextureB >> 32u) & 0xffffu;
	user[6] = 512u;
	user[7] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	const IR::SrtRuntime       runtime {.user_data = user, .runtime_compute_buffer_addresses = true};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "live formatted decoder: runtime compute buffer materializes");
	const bool has_live = std::ranges::any_of(specialization.buffers, [](const auto& buffer) {
		constexpr auto live_mask = IR::RuntimeBufferAddressing | IR::RuntimeBufferFormat;
		return (buffer.packed_stride & live_mask) == live_mask;
	});
	Check(has_live, "live formatted decoder: specialization marks live buffer format");
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	Check(!compiled.spirv.empty(), "live formatted decoder: the module compiles");
	if (compiled.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(compiled.spirv, valid);
	Check(valid, "live formatted decoder: the module validates: " + messages);
	const auto instructions = Parse(compiled.spirv);
	uint32_t   decoder_id   = 0;
	bool       has_legacy   = false;
	for (const auto& inst: instructions) {
		if (inst.op != spv::OpName || inst.words.size() < 3u) continue;
		const auto name = ReadSpirvString(inst.words.subspan(2u));
		if (name == "decode_live_buffer_component") decoder_id = inst.words[1];
		if (name == "convert_buffer_component" || name == "decode_formatted_element") has_legacy = true;
	}
	Check(decoder_id != 0u, "live formatted decoder: emits decode_live_buffer_component");
	Check(!has_legacy, "live formatted decoder: omits legacy switch-based decoders");
	size_t labels = 0, switches = 0, cond_branches = 0;
	bool   inside = false;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpFunction && inst.words.size() >= 3u && inst.words[2] == decoder_id) inside = true;
		if (!inside) continue;
		labels += inst.op == spv::OpLabel ? 1u : 0u;
		switches += inst.op == spv::OpSwitch ? 1u : 0u;
		cond_branches += inst.op == spv::OpBranchConditional ? 1u : 0u;
		if (inst.op == spv::OpFunctionEnd) break;
	}
	Check(labels == 1u && switches == 0u && cond_branches == 0u,
	      "live formatted decoder: helper is single-block and branchless");
	size_t module_switches = 0;
	bool   has_subword_cap = false;
	for (const auto& inst: instructions) {
		module_switches += inst.op == spv::OpSwitch ? 1u : 0u;
		if (inst.op == spv::OpCapability && inst.words.size() >= 2u &&
		    (inst.words[1] == spv::CapabilityStorageBuffer8BitAccess ||
		     inst.words[1] == spv::CapabilityStorageBuffer16BitAccess)) {
			has_subword_cap = true;
		}
	}
	Check(module_switches == 0u, "live formatted decoder: read-only module emits zero switches");
	Check(!has_subword_cap, "live formatted decoder: read-only module omits subword storage capabilities");
	std::printf("%s: live formatted decoder: %zu label(s), %zu switch(es), %zu module switch(es), %zu branch(es), %zu words\n",
	            g_name, labels, switches, module_switches, cond_branches, compiled.spirv.size());
}

void CheckBranchlessRobustRawLoad() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code {0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c0000u,
	                                  0xe0701000u, 0x80010201u, 0xbf810000u};
	std::array<uint32_t, 16>    user {};
	user[0] = static_cast<uint32_t>(TextureA);
	user[1] = static_cast<uint32_t>(TextureA >> 32u) & 0xffffu;
	user[2] = 512u;
	user[3] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	user[4] = static_cast<uint32_t>(TextureB);
	user[5] = static_cast<uint32_t>(TextureB >> 32u) & 0xffffu;
	user[6] = 512u;
	user[7] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);

	const auto compile = [&](bool robust_buffer_access) {
		auto profile                 = Recompiler::Spirv::DefaultProfile;
		profile.robust_buffer_access = robust_buffer_access;
		Recompiler::CompileOptions options;
		options.stage              = ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = 0x51a1u;
		options.dump_ir            = false;
		options.profile            = &profile;
		options.user_data          = plan_user_data;
		options.input_info.compute = &info;
		const auto               source     = Recompiler::PrepareShaderSource(code, options);
		auto                     translated = Recompiler::TranslateProgram(source.decoded, options);
		const auto               plan       = IR::ExtractResourcePlan(translated.program);
		const IR::SrtRuntime     runtime {.user_data = user, .runtime_compute_buffer_addresses = true};
		IR::ResourceSnapshot     snapshot;
		IR::ResourceSpecialization specialization;
		Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
		      "robust raw load: raw compute buffer materializes");
		return Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	};

	const auto fallback = compile(false);
	const auto robust   = compile(true);
	Check(!fallback.spirv.empty() && !robust.spirv.empty(), "robust raw load: both variants compile");
	if (fallback.spirv.empty() || robust.spirv.empty()) return;

	bool       valid_fallback = false;
	bool       valid_robust   = false;
	const auto msg_fallback   = ValidationMessages(fallback.spirv, valid_fallback);
	const auto msg_robust     = ValidationMessages(robust.spirv, valid_robust);
	Check(valid_fallback, "robust raw load: non-robust variant validates: " + msg_fallback);
	Check(valid_robust, "robust raw load: robust variant validates: " + msg_robust);

	const auto count_op = [](const std::vector<uint32_t>& spirv, spv::Op op) {
		size_t count = 0;
		for (const auto& inst: Parse(spirv)) count += inst.op == op ? 1u : 0u;
		return count;
	};
	const auto fallback_branches = count_op(fallback.spirv, spv::OpBranchConditional);
	const auto robust_branches   = count_op(robust.spirv, spv::OpBranchConditional);
	const auto fallback_selects  = count_op(fallback.spirv, spv::OpSelect);
	const auto robust_selects    = count_op(robust.spirv, spv::OpSelect);
	Check(robust_branches < fallback_branches,
	      "robust raw load: robust variant drops raw load conditional branch");
	Check(robust_selects > fallback_selects,
	      "robust raw load: robust variant emits branchless OpSelect");
	std::printf("%s: robust raw load: branches %zu -> %zu, selects %zu -> %zu\n", g_name, fallback_branches,
	            robust_branches, fallback_selects, robust_selects);
}

void CheckLiveFormattedOutlining() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code {
	    0x34020082u,
	    0xe00c1000u, 0x80000201u,
	    0xe00c1010u, 0x80000601u,
	    0xe00c1020u, 0x80000a01u,
	    0xe00c1030u, 0x80000e01u,
	    0xbf8c0000u,
	    0xe01c1000u, 0x80010201u,
	    0xe01c1010u, 0x80010601u,
	    0xe01c1020u, 0x80010a01u,
	    0xe01c1030u, 0x80010e01u,
	    0xbf810000u,
	};
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x51a2u;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan       = IR::ExtractResourcePlan(translated.program);
	std::array<uint32_t, 16> user {};
	user[0] = static_cast<uint32_t>(TextureA);
	user[1] = static_cast<uint32_t>(TextureA >> 32u) & 0xffffu;
	user[2] = 512u;
	user[3] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	user[4] = static_cast<uint32_t>(TextureB);
	user[5] = static_cast<uint32_t>(TextureB >> 32u) & 0xffffu;
	user[6] = 512u;
	user[7] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	const IR::SrtRuntime       runtime {.user_data = user, .runtime_compute_buffer_addresses = true};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "live formatted outlining: runtime compute buffer materializes");
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	Check(!compiled.spirv.empty(), "live formatted outlining: the module compiles");
	if (compiled.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(compiled.spirv, valid);
	Check(valid, "live formatted outlining: the module validates: " + messages);
	const auto instructions = Parse(compiled.spirv);
	uint32_t   load_helper  = 0;
	uint32_t   store_helper = 0;
	for (const auto& inst: instructions) {
		if (inst.op != spv::OpName || inst.words.size() < 3u) continue;
		const auto name = ReadSpirvString(inst.words.subspan(2u));
		if (name.starts_with("load_live_formatted_")) load_helper = inst.words[1];
		if (name.starts_with("store_live_formatted_")) store_helper = inst.words[1];
	}
	Check(load_helper != 0u, "live formatted outlining: emits shared load_live_formatted helper");
	Check(store_helper != 0u, "live formatted outlining: emits shared store_live_formatted helper");
	size_t load_calls  = 0;
	size_t store_calls = 0;
	for (const auto& inst: instructions) {
		if (inst.op != spv::OpFunctionCall || inst.words.size() < 4u) continue;
		if (inst.words[3] == load_helper) ++load_calls;
		if (inst.words[3] == store_helper) ++store_calls;
	}
	Check(load_calls == 4u, "live formatted outlining: calls load helper 4 times");
	Check(store_calls == 4u, "live formatted outlining: calls store helper 4 times");
	std::printf("%s: live formatted outlining: load_calls=%zu store_calls=%zu words=%zu\n",
	            g_name, load_calls, store_calls, compiled.spirv.size());
}

void CheckImageHeapOutlining() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code {
	    0xf4080600u, 0xfa000100u, 0x7e080d00u, 0x060808f0u, 0x100808ffu, 0x3c800000u, 0x7e0a02f0u, 0x340c0084u,
	    0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7e160280u, 0xbe830380u, 0xbf0a0203u, 0xbf840022u, 0x8f248503u,
	    0xf40c0200u, 0x48000000u, 0xbf8cc07fu,
	    0xf09c0f08u, 0x00c20004u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0xf09c0f08u, 0x00c20005u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0xf09c0f08u, 0x00c20006u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0xf09c0f08u, 0x00c20007u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0x80038103u, 0xbf82ffdcu, 0xe0781000u, 0x80010806u, 0xbf810000u,
	};
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x4eb1u;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	options.generic_graphics   = true;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1 || plan.info.buffers.empty() ||
	    !plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor) {
		Check(false, "image heap outlining: fixture has one image read through a descriptor table");
		return;
	}
	auto& indirect        = plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	indirect->table_source = plan.info.buffers.front().source;
	indirect->table_scalar = true;
	indirect->table_array  = false;
	indirect->table_maximum = 2u;
	plan.info.images.front().dimension = Recompiler::Decoder::ImageDimension::Dim2DArray;
	translated.program.descriptor_sources = plan.descriptor_sources;
	IR::ResourceSpecialization shape;
	plan.stage = ShaderType::Pixel;
	const char* reason = nullptr;
	const bool  accepted = IR::GenericGraphicsShape(plan, shape, &reason);
	plan.stage = ShaderType::Compute;
	Check(accepted, std::string("image heap outlining: generic form accepted: ") + (reason ? reason : ""));
	if (!accepted) return;
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, shape, 0);
	Check(!compiled.spirv.empty(), "image heap outlining: the module compiles");
	if (compiled.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(compiled.spirv, valid);
	Check(valid, "image heap outlining: the module validates: " + messages);
	const auto instructions = Parse(compiled.spirv);
	uint32_t   heap_helper  = 0;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpName && inst.words.size() >= 3u &&
		    ReadSpirvString(inst.words.subspan(2u)) == "sample_image_heap") {
			heap_helper = inst.words[1];
		}
	}
	Check(heap_helper != 0u, "image heap outlining: emits sample_image_heap helper");
	size_t   heap_calls  = 0;
	size_t   switches    = 0;
	size_t   ptr_convs   = 0;
	uint32_t first_entry = 0;
	bool     same_entry  = true;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpFunctionCall && inst.words.size() >= 5u && inst.words[3] == heap_helper) {
			++heap_calls;
			if (first_entry == 0u) first_entry = inst.words[4];
			else if (inst.words[4] != first_entry) same_entry = false;
		}
		if (inst.op == spv::OpSwitch) ++switches;
		if (inst.op == spv::OpConvertUToPtr) ++ptr_convs;
	}
	Check(heap_calls == 4u, "image heap outlining: calls sample_image_heap 4 times");
	Check(switches == 1u, "image heap outlining: emits only 1 OpSwitch");
	Check(first_entry != 0u && same_entry,
	      "image heap outlining: all 4 calls reuse the same image heap entry ID");
	Check(ptr_convs == 4u,
	      "image heap outlining: emits only 1 image heap BDA lookup (plus 3 dispatch extents)");
	std::printf("%s: image heap outlining: calls=%zu switches=%zu ptr_convs=%zu words=%zu\n",
	            g_name, heap_calls, switches, ptr_convs, compiled.spirv.size());
}

void CheckLiveFormattedOutliningDualLane() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 32;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code {
	    0x34020082u,
	    0x7e140500u,
	    0x4a02020au,
	    0xe00c1000u, 0x80000201u,
	    0xe00c1010u, 0x80000601u,
	    0xe00c1020u, 0x80000a01u,
	    0xe00c1030u, 0x80000e01u,
	    0xbf8c0000u,
	    0xe01c1000u, 0x80010201u,
	    0xe01c1010u, 0x80010601u,
	    0xe01c1020u, 0x80010a01u,
	    0xe01c1030u, 0x80010e01u,
	    0xbf810000u,
	};
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.wave_lane_pairs    = true;
	options.shader_hash        = 0x51a3u;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan       = IR::ExtractResourcePlan(translated.program);
	std::array<uint32_t, 16> user {};
	user[0] = static_cast<uint32_t>(TextureA);
	user[1] = static_cast<uint32_t>(TextureA >> 32u) & 0xffffu;
	user[2] = 512u;
	user[3] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	user[4] = static_cast<uint32_t>(TextureB);
	user[5] = static_cast<uint32_t>(TextureB >> 32u) & 0xffffu;
	user[6] = 512u;
	user[7] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	const IR::SrtRuntime       runtime {.user_data = user, .runtime_compute_buffer_addresses = true};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "live formatted dual-lane outlining: runtime compute buffer materializes");
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	Check(!compiled.spirv.empty(), "live formatted dual-lane outlining: the module compiles");
	if (compiled.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(compiled.spirv, valid);
	Check(valid, "live formatted dual-lane outlining: the module validates: " + messages);
	const auto instructions = Parse(compiled.spirv);
	uint32_t   load_h0 = 0, load_h1 = 0, store_h0 = 0, store_h1 = 0;
	for (const auto& inst: instructions) {
		if (inst.op != spv::OpName || inst.words.size() < 3u) continue;
		const auto name = ReadSpirvString(inst.words.subspan(2u));
		if (name.starts_with("load_live_formatted_")) {
			if (name.ends_with("_h1")) load_h1 = inst.words[1];
			else load_h0 = inst.words[1];
		}
		if (name.starts_with("store_live_formatted_")) {
			if (name.ends_with("_h1")) store_h1 = inst.words[1];
			else store_h0 = inst.words[1];
		}
	}
	Check(load_h0 != 0u && load_h1 != 0u, "live formatted dual-lane outlining: emits distinct half-0 and half-1 load helpers");
	Check(store_h0 != 0u && store_h1 != 0u, "live formatted dual-lane outlining: emits distinct half-0 and half-1 store helpers");
	size_t load_h0_calls = 0, load_h1_calls = 0, store_h0_calls = 0, store_h1_calls = 0;
	for (const auto& inst: instructions) {
		if (inst.op != spv::OpFunctionCall || inst.words.size() < 4u) continue;
		if (inst.words[3] == load_h0) ++load_h0_calls;
		if (inst.words[3] == load_h1) ++load_h1_calls;
		if (inst.words[3] == store_h0) ++store_h0_calls;
		if (inst.words[3] == store_h1) ++store_h1_calls;
	}
	Check(load_h0_calls == 4u && load_h1_calls == 4u,
	      "live formatted dual-lane outlining: calls each load half helper 4 times");
	Check(store_h0_calls == 4u && store_h1_calls == 4u,
	      "live formatted dual-lane outlining: calls each store half helper 4 times");
	std::printf("%s: live formatted dual-lane outlining: load=%zu/%zu store=%zu/%zu words=%zu\n",
	            g_name, load_h0_calls, load_h1_calls, store_h0_calls, store_h1_calls, compiled.spirv.size());
}

void CheckImageHeapOutliningD16() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code {
	    0xf4080600u, 0xfa000100u, 0x7e080d00u, 0x060808f0u, 0x100808ffu, 0x3c800000u, 0x7e0a02f0u, 0x340c0084u,
	    0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7e160280u, 0xbe830380u, 0xbf0a0203u, 0xbf840022u, 0x8f248503u,
	    0xf40c0200u, 0x48000000u, 0xbf8cc07fu,
	    0xf09c0f08u, 0x80c20004u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0xf09c0f08u, 0x80c20005u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0xf09c0f08u, 0x80c20006u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0xf09c0f08u, 0x80c20007u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0x80038103u, 0xbf82ffdcu, 0xe0781000u, 0x80010806u, 0xbf810000u,
	};
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x4eb2u;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	options.generic_graphics   = true;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1 || plan.info.buffers.empty() ||
	    !plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor) {
		Check(false, "image heap d16 outlining: fixture has one image read through a descriptor table");
		return;
	}
	auto& indirect          = plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	indirect->table_source  = plan.info.buffers.front().source;
	indirect->table_scalar  = true;
	indirect->table_array   = false;
	indirect->table_maximum = 2u;
	plan.info.images.front().dimension = Recompiler::Decoder::ImageDimension::Dim2DArray;
	translated.program.descriptor_sources = plan.descriptor_sources;
	IR::ResourceSpecialization shape;
	plan.stage = ShaderType::Pixel;
	const char* reason   = nullptr;
	const bool  accepted = IR::GenericGraphicsShape(plan, shape, &reason);
	plan.stage = ShaderType::Compute;
	Check(accepted, std::string("image heap d16 outlining: generic form accepted: ") + (reason ? reason : ""));
	if (!accepted) return;
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, shape, 0);
	Check(!compiled.spirv.empty(), "image heap d16 outlining: the module compiles");
	if (compiled.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(compiled.spirv, valid);
	Check(valid, "image heap d16 outlining: the module validates: " + messages);
	const auto instructions = Parse(compiled.spirv);
	uint32_t   heap_helper  = 0;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpName && inst.words.size() >= 3u &&
		    ReadSpirvString(inst.words.subspan(2u)) == "sample_image_heap") {
			heap_helper = inst.words[1];
		}
	}
	Check(heap_helper != 0u, "image heap d16 outlining: emits sample_image_heap helper");
	size_t pack_half_in_helper = 0;
	bool   in_helper           = false;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpFunction && inst.words.size() >= 3u && inst.words[2] == heap_helper) in_helper = true;
		if (in_helper && inst.op == spv::OpExtInst && inst.words.size() >= 5u &&
		    inst.words[4] == static_cast<uint32_t>(GLSLstd450PackHalf2x16)) {
			++pack_half_in_helper;
		}
		if (in_helper && inst.op == spv::OpFunctionEnd) break;
	}
	Check(pack_half_in_helper >= 2u,
	      "image heap d16 outlining: helper packs both D16 dwords for dmask 0xf");
	std::printf("%s: image heap d16 outlining: pack_half_in_helper=%zu words=%zu\n",
	            g_name, pack_half_in_helper, compiled.spirv.size());
}

void CheckImageHeapOutliningWaveSplit() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 32;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code {
	    0xf4080600u, 0xfa000100u, 0x7e080d00u, 0x060808f0u, 0x100808ffu, 0x3c800000u, 0x7e0a02f0u, 0x340c0084u,
	    0x7e140500u, 0x4a0c0c0au,
	    0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7e160280u, 0xbe830380u, 0xbf0a0203u, 0xbf840022u, 0x8f248503u,
	    0xf40c0200u, 0x48000000u, 0xbf8cc07fu,
	    0xf09c0f08u, 0x00c20004u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0xf09c0f08u, 0x00c20005u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0xf09c0f08u, 0x00c20006u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0xf09c0f08u, 0x00c20007u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x3a16070bu,
	    0x80038103u, 0xbf82ffdcu, 0xe0781000u, 0x80010806u, 0xbf810000u,
	};
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x4eb3u;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	options.generic_graphics   = true;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1 || plan.info.buffers.empty() ||
	    !plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor) {
		Check(false, "image heap wave-split outlining: fixture has one image read through a descriptor table");
		return;
	}
	auto& indirect          = plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	indirect->table_source  = plan.info.buffers.front().source;
	indirect->table_scalar  = true;
	indirect->table_array   = false;
	indirect->table_maximum = 2u;
	plan.info.images.front().dimension = Recompiler::Decoder::ImageDimension::Dim2DArray;
	translated.program.descriptor_sources = plan.descriptor_sources;
	IR::ResourceSpecialization shape;
	plan.stage = ShaderType::Pixel;
	const char* reason   = nullptr;
	const bool  accepted = IR::GenericGraphicsShape(plan, shape, &reason);
	plan.stage = ShaderType::Compute;
	Check(accepted, std::string("image heap wave-split outlining: generic form accepted: ") + (reason ? reason : ""));
	if (!accepted) return;
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, shape, 0);
	Check(!compiled.spirv.empty(), "image heap wave-split outlining: marked module compiles");
	if (compiled.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(compiled.spirv, valid);
	Check(valid, "image heap wave-split outlining: marked module validates: " + messages);
	const auto instructions = Parse(compiled.spirv);
	uint32_t   heap_helper  = 0;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpName && inst.words.size() >= 3u &&
		    ReadSpirvString(inst.words.subspan(2u)) == "sample_image_heap") {
			heap_helper = inst.words[1];
		}
	}
	Check(heap_helper != 0u, "image heap wave-split outlining: marked module emits sample_image_heap helper");
	size_t heap_calls = 0;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpFunctionCall && inst.words.size() >= 4u && inst.words[3] == heap_helper) ++heap_calls;
	}
	Check(heap_calls == 8u, "image heap wave-split outlining: marked module calls sample_image_heap 8 times in lane pairs");

	auto direct_translated = Recompiler::TranslateProgram(source.decoded, options);
	direct_translated.program.descriptor_sources[plan.info.images.front().source].indirect_descriptor.reset();
	const auto direct_compiled = Recompiler::CompileProgram(std::move(direct_translated), options, shape, 0);
	Check(!direct_compiled.spirv.empty(), "image heap wave-split outlining: direct heap module compiles");
	if (direct_compiled.spirv.empty()) return;
	bool       direct_valid    = false;
	const auto direct_messages = ValidationMessages(direct_compiled.spirv, direct_valid);
	Check(direct_valid, "image heap wave-split outlining: direct heap module validates: " + direct_messages);
	const auto direct_insts = Parse(direct_compiled.spirv);
	uint32_t   direct_helper = 0;
	bool       has_subgroup_id = false;
	for (const auto& inst: direct_insts) {
		if (inst.op == spv::OpName && inst.words.size() >= 3u &&
		    ReadSpirvString(inst.words.subspan(2u)) == "sample_image_heap") {
			direct_helper = inst.words[1];
		}
		if (inst.op == spv::OpDecorate && inst.words.size() >= 4u &&
		    inst.words[2] == spv::DecorationBuiltIn && inst.words[3] == spv::BuiltInSubgroupId) {
			has_subgroup_id = true;
		}
	}
	Check(has_subgroup_id, "image heap wave-split outlining: direct heap module splits across subgroups");
	Check(direct_helper != 0u, "image heap wave-split outlining: direct heap module emits sample_image_heap helper");
	size_t direct_calls = 0;
	for (const auto& inst: direct_insts) {
		if (inst.op == spv::OpFunctionCall && inst.words.size() >= 4u && inst.words[3] == direct_helper) ++direct_calls;
	}
	Check(direct_calls == 4u, "image heap wave-split outlining: direct heap module calls sample_image_heap 4 times");
	std::printf("%s: image heap wave-split outlining: marked_calls=%zu direct_split=%d direct_calls=%zu words=%zu\n",
	            g_name, heap_calls, has_subgroup_id ? 1 : 0, direct_calls, direct_compiled.spirv.size());
}

std::map<uint32_t, uint32_t> FunctionControls(const std::vector<Instruction>& instructions) {
	std::map<uint32_t, uint32_t> controls;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpFunction && inst.words.size() >= 5u) controls[inst.words[2]] = inst.words[3];
	}
	return controls;
}

std::map<uint32_t, std::string> FunctionNames(const std::vector<Instruction>& instructions) {
	std::map<uint32_t, std::string> names;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpName && inst.words.size() >= 3u) names[inst.words[1]] = ReadSpirvString(inst.words.subspan(2u));
	}
	return names;
}

bool FunctionBranchesBeforeLoad(const std::vector<Instruction>& instructions, uint32_t function_id) {
	bool in_fn = false, in_entry = false;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpFunction && inst.words.size() >= 3u) {
			in_fn = inst.words[2] == function_id;
			continue;
		}
		if (!in_fn) continue;
		if (inst.op == spv::OpFunctionEnd) break;
		if (inst.op == spv::OpLabel) {
			if (in_entry) return false;
			in_entry = true;
			continue;
		}
		if (!in_entry) continue;
		if (inst.op == spv::OpLoad) return false;
		if (inst.op == spv::OpBranchConditional) return true;
	}
	return false;
}

size_t CountOpInFunction(const std::vector<Instruction>& instructions, uint32_t function_id, spv::Op opcode) {
	bool   in_fn = false;
	size_t count = 0;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpFunction && inst.words.size() >= 3u) {
			in_fn = inst.words[2] == function_id;
			continue;
		}
		if (!in_fn) continue;
		if (inst.op == spv::OpFunctionEnd) break;
		if (inst.op == opcode) ++count;
	}
	return count;
}

size_t CountSetupLoadsInFunction(const std::vector<Instruction>& insts, uint32_t function_id) {
	std::map<uint32_t, uint32_t> ptr_storage;
	std::map<uint32_t, uint32_t> value_type;
	std::map<uint32_t, uint32_t> root_var;
	for (const auto& inst: insts) {
		if (inst.op == spv::OpTypePointer && inst.words.size() >= 4u) {
			ptr_storage[inst.words[1]] = inst.words[2];
		} else if (inst.op == spv::OpVariable && inst.words.size() >= 4u) {
			value_type[inst.words[2]] = inst.words[1];
			root_var[inst.words[2]]   = inst.words[2];
		} else if ((inst.op == spv::OpAccessChain || inst.op == spv::OpInBoundsAccessChain) && inst.words.size() >= 4u) {
			value_type[inst.words[2]] = inst.words[1];
			const auto it             = root_var.find(inst.words[3]);
			root_var[inst.words[2]]   = it != root_var.end() ? it->second : inst.words[3];
		} else if (inst.op == spv::OpFunctionParameter && inst.words.size() >= 3u) {
			value_type[inst.words[2]] = inst.words[1];
		}
	}
	bool   in_fn = false;
	size_t count = 0;
	for (const auto& inst: insts) {
		if (inst.op == spv::OpFunction && inst.words.size() >= 3u) {
			in_fn = inst.words[2] == function_id;
			continue;
		}
		if (!in_fn) continue;
		if (inst.op == spv::OpFunctionEnd) break;
		if (inst.op == spv::OpLoad && inst.words.size() >= 4u) {
			const auto ptr     = inst.words[3];
			const auto root_it = root_var.find(ptr);
			const auto root    = root_it != root_var.end() ? root_it->second : ptr;
			const auto type_it = value_type.find(root);
			if (type_it == value_type.end()) continue;
			const auto cls_it = ptr_storage.find(type_it->second);
			if (cls_it == ptr_storage.end()) continue;
			if (cls_it->second == spv::StorageClassUniform || cls_it->second == spv::StorageClassPushConstant ||
			    cls_it->second == spv::StorageClassPrivate) {
				++count;
			}
		}
	}
	return count;
}

void CheckLiveFormattedOutliningControlAndSetup() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	std::array<uint32_t, 16>    user {};
	user[0] = static_cast<uint32_t>(TextureA);
	user[1] = static_cast<uint32_t>(TextureA >> 32u) & 0xffffu;
	user[2] = 512u;
	user[3] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	user[4] = static_cast<uint32_t>(TextureB);
	user[5] = static_cast<uint32_t>(TextureB >> 32u) & 0xffffu;
	user[6] = 512u;
	user[7] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	const IR::SrtRuntime runtime {.user_data = user, .runtime_compute_buffer_addresses = true};

	auto compile_code = [&](const std::vector<uint32_t>& code, uint64_t hash) {
		Recompiler::CompileOptions options;
		options.stage              = ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = hash;
		options.dump_ir            = false;
		options.emit_debug_info    = true;
		options.user_data          = plan_user_data;
		options.input_info.compute = &info;
		const auto                 source     = Recompiler::PrepareShaderSource(code, options);
		auto                       translated = Recompiler::TranslateProgram(source.decoded, options);
		const auto                 plan       = IR::ExtractResourcePlan(translated.program);
		IR::ResourceSnapshot       snapshot;
		IR::ResourceSpecialization specialization;
		Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
		      "live formatted control: runtime compute buffer materializes");
		const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
		Check(!compiled.spirv.empty(), "live formatted control: module compiles");
		bool       valid    = false;
		const auto messages = ValidationMessages(compiled.spirv, valid);
		Check(valid, "live formatted control: module validates: " + messages);
		return compiled.spirv;
	};

	{
		const std::vector<uint32_t> code {
		    0x34020082u,
		    0xe00c1000u, 0x80000201u, 0xe00c1010u, 0x80000601u,
		    0xe00c1020u, 0x80000a01u, 0xe00c1030u, 0x80000e01u,
		    0xbf8c0000u,
		    0xe01c1000u, 0x80010201u, 0xe01c1010u, 0x80010601u,
		    0xe01c1020u, 0x80010a01u, 0xe01c1030u, 0x80010e01u,
		    0xbf810000u,
		};
		const auto spirv    = compile_code(code, 0x51a4u);
		const auto insts    = Parse(spirv);
		const auto names    = FunctionNames(insts);
		const auto controls = FunctionControls(insts);
		uint32_t   load_fn = 0, store_fn = 0, decode_fn = 0, encode_fn = 0;
		for (const auto& [id, name]: names) {
			if (name.starts_with("load_live_formatted_")) load_fn = id;
			if (name.starts_with("store_live_formatted_")) store_fn = id;
			if (name == "decode_live_buffer_component") decode_fn = id;
			if (name == "encode_formatted_buffer_d32") encode_fn = id;
		}
		Check(load_fn != 0u && store_fn != 0u && decode_fn != 0u && encode_fn != 0u,
		      "live formatted control (4 calls): expected helpers emitted");
		Check(controls.at(load_fn) == spv::FunctionControlMaskNone,
		      "live formatted control (4 calls): load_live_formatted is MaskNone");
		Check(controls.at(store_fn) == spv::FunctionControlMaskNone,
		      "live formatted control (4 calls): store_live_formatted is MaskNone");
		Check(controls.at(decode_fn) == spv::FunctionControlMaskNone,
		      "live formatted control (4 calls): decode_live_buffer_component is not DontInline");
		Check(controls.at(encode_fn) == spv::FunctionControlMaskNone,
		      "live formatted control (4 calls): encode_formatted_buffer_d32 is not DontInline");
		Check(CountOpInFunction(insts, load_fn, spv::OpUMod) == 0u,
		      "live formatted control (4 calls): load_live_formatted emits 0 OpUMod");
		Check(CountOpInFunction(insts, store_fn, spv::OpUMod) == 0u,
		      "live formatted control (4 calls): store_live_formatted emits 0 OpUMod");
		Check(CountSetupLoadsInFunction(insts, load_fn) == 0u,
		      "live formatted control (4 calls): load_live_formatted hoists setup loads");
		Check(CountSetupLoadsInFunction(insts, store_fn) == 0u,
		      "live formatted control (4 calls): store_live_formatted hoists setup loads");
		Check(FunctionBranchesBeforeLoad(insts, load_fn),
		      "live formatted control (4 calls): load_live_formatted guards setup behind active");
		Check(FunctionBranchesBeforeLoad(insts, store_fn),
		      "live formatted control (4 calls): store_live_formatted guards setup behind active");
	}
	{
		const std::vector<uint32_t> code {
		    0x34020082u,
		    0xe0001000u, 0x80000201u, 0xe0001010u, 0x80000301u,
		    0xe0001020u, 0x80000401u, 0xe0001030u, 0x80000501u,
		    0xbf8c0000u,
		    0xe01c1000u, 0x80010201u,
		    0xbf810000u,
		};
		const auto spirv = compile_code(code, 0x51a5u);
		const auto insts = Parse(spirv);
		const auto names = FunctionNames(insts);
		uint32_t   load_fn = 0;
		for (const auto& [id, name]: names) {
			if (name.starts_with("load_live_formatted_")) load_fn = id;
		}
		Check(load_fn != 0u, "live formatted 1-component: emits load_live_formatted");
		if (load_fn != 0u) {
			Check(CountOpInFunction(insts, load_fn, spv::OpUMod) == 0u,
			      "live formatted 1-component: emits 0 OpUMod");
			Check(CountSetupLoadsInFunction(insts, load_fn) == 0u,
			      "live formatted 1-component: hoists setup loads");
		}
	}
	{
		const std::vector<uint32_t> code {
		    0x34020082u, 0x7e040280u,
		    0xe00c1000u, 0x80000601u, 0x4a040506u,
		    0xe00c1010u, 0x80000601u, 0x4a040506u,
		    0xe00c1020u, 0x80000601u, 0x4a040506u,
		    0xe00c1030u, 0x80000601u, 0x4a040506u,
		    0xe00c1040u, 0x80000601u, 0x4a040506u,
		    0xe00c1050u, 0x80000601u, 0x4a040506u,
		    0xe00c1060u, 0x80000601u, 0x4a040506u,
		    0xe00c1070u, 0x80000601u, 0x4a040506u,
		    0xbf8c0000u,
		    0xe01c1000u, 0x80010201u,
		    0xbf810000u,
		};
		const auto spirv    = compile_code(code, 0x51a6u);
		const auto insts    = Parse(spirv);
		const auto names    = FunctionNames(insts);
		const auto controls = FunctionControls(insts);
		uint32_t   load_fn = 0, decode_fn = 0;
		for (const auto& [id, name]: names) {
			if (name.starts_with("load_live_formatted_")) load_fn = id;
			if (name == "decode_live_buffer_component") decode_fn = id;
		}
		Check(load_fn != 0u && decode_fn != 0u, "live formatted control (8 calls): helpers emitted");
		if (load_fn != 0u && decode_fn != 0u) {
			Check(controls.at(load_fn) == spv::FunctionControlMaskNone,
			      "live formatted control (8 calls): load_live_formatted stays MaskNone");
			Check(controls.at(decode_fn) == spv::FunctionControlMaskNone,
			      "live formatted control (8 calls): decode_live_buffer_component stays MaskNone");
			Check(CountOpInFunction(insts, load_fn, spv::OpUMod) == 0u,
			      "live formatted control (8 calls): load_live_formatted emits 0 OpUMod");
			Check(CountSetupLoadsInFunction(insts, load_fn) == 0u,
			      "live formatted control (8 calls): load_live_formatted hoists setup loads");
		}
	}
	{
		const std::vector<uint32_t> code {
		    0x34020082u,
		    0x7e080280u, 0x7e0a0280u,
		    0xdc308000u, 0x067d0004u,
		    0xbf8c3f70u,
		    0xe00c1000u, 0x80000201u, 0xe00c1010u, 0x80000a01u,
		    0xbf8c0000u,
		    0x4a040506u,
		    0xe01c1000u, 0x80010201u,
		    0xbf810000u,
		};
		const auto spirv    = compile_code(code, 0x51a7u);
		const auto insts    = Parse(spirv);
		const auto names    = FunctionNames(insts);
		const auto controls = FunctionControls(insts);
		bool       saw_bda  = false;
		for (const auto& [id, name]: names) {
			if (name.starts_with("bda_") || name.starts_with("get_bda_pointer")) {
				saw_bda = true;
				Check(controls.at(id) == spv::FunctionControlMaskNone,
				      "live formatted + BDA: " + name + " must not be DontInline");
			}
		}
		Check(saw_bda, "live formatted + BDA: BDA helper emitted");
	}
}

void CheckImageHeapNonUniformAndNoSubgroupInHelper() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	auto make_code = [](uint32_t samples) {
		const uint32_t fwd_words  = 6u + samples * 7u;
		const uint32_t back_words = static_cast<uint32_t>(-static_cast<int32_t>(8u + samples * 7u)) & 0xffffu;
		std::vector<uint32_t> code {
		    0xf4080600u, 0xfa000100u, 0x7e080d00u, 0x060808f0u, 0x100808ffu, 0x3c800000u, 0x7e0a02f0u, 0x340c0084u,
		    0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7e160280u, 0xbe830380u, 0xbf0a0203u, 0xbf840000u | fwd_words,
		    0x8f248503u, 0xf40c0200u, 0x48000000u, 0xbf8cc07fu,
		};
		for (uint32_t i = 0; i < samples; ++i) {
			code.insert(code.end(), {0xf09c0f08u, 0x00c20004u + (i & 3u), 0xbf8c3f70u, 0x3a100108u, 0x3a120309u,
			                         0x3a14050au, 0x3a16070bu});
		}
		code.insert(code.end(), {0x80038103u, 0xbf820000u | back_words, 0xe0781000u, 0x80010806u, 0xbf810000u});
		return code;
	};
	for (const uint32_t samples: {4u, 8u}) {
		Recompiler::CompileOptions options;
		options.stage              = ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = 0x4eb4u + samples;
		options.dump_ir            = false;
		options.emit_debug_info    = true;
		options.user_data          = plan_user_data;
		options.input_info.compute = &info;
		options.generic_graphics   = true;
		const auto source     = Recompiler::PrepareShaderSource(make_code(samples), options);
		auto       translated = Recompiler::TranslateProgram(source.decoded, options);
		auto       plan       = IR::ExtractResourcePlan(translated.program);
		auto&      indirect   = plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
		indirect->table_source  = plan.info.buffers.front().source;
		indirect->table_scalar  = true;
		indirect->table_array   = false;
		indirect->table_maximum = 2u;
		plan.info.images.front().dimension    = Recompiler::Decoder::ImageDimension::Dim2DArray;
		translated.program.descriptor_sources = plan.descriptor_sources;
		IR::ResourceSpecialization shape;
		plan.stage          = ShaderType::Pixel;
		const char* reason  = nullptr;
		const bool  accepted = IR::GenericGraphicsShape(plan, shape, &reason);
		plan.stage          = ShaderType::Compute;
		Check(accepted, std::string("image heap nonuniform: generic form accepted: ") + (reason ? reason : ""));
		if (!accepted) continue;
		const auto compiled = Recompiler::CompileProgram(std::move(translated), options, shape, 0);
		Check(!compiled.spirv.empty(), "image heap nonuniform: compiles");
		bool       valid    = false;
		const auto messages = ValidationMessages(compiled.spirv, valid);
		Check(valid, "image heap nonuniform: validates: " + messages);
		const auto insts    = Parse(compiled.spirv);
		const auto names    = FunctionNames(insts);
		const auto controls = FunctionControls(insts);
		uint32_t   helper   = 0;
		for (const auto& [id, name]: names) {
			if (name == "sample_image_heap") helper = id;
		}
		Check(helper != 0u, "image heap nonuniform: sample_image_heap emitted");
		Check(controls.at(helper) == spv::FunctionControlMaskNone,
		      "image heap nonuniform: sample_image_heap stays MaskNone");
		Check(CountOpInFunction(insts, helper, spv::OpGroupNonUniformBroadcastFirst) == 0u &&
		          CountOpInFunction(insts, helper, spv::OpGroupNonUniformElect) == 0u,
		      "image heap nonuniform: no subgroup ops inside sample_image_heap");
		std::map<uint32_t, bool> nonuniform;
		std::map<uint32_t, uint32_t> uc_img_ptrs;
		std::map<uint32_t, uint32_t> ptr_storage;
		std::map<uint32_t, uint32_t> type_ops;
		for (const auto& inst: insts) {
			if (inst.op == spv::OpDecorate && inst.words.size() >= 3u && inst.words[2] == spv::DecorationNonUniform) {
				nonuniform[inst.words[1]] = true;
			}
			if (inst.op == spv::OpTypeImage && inst.words.size() >= 2u) type_ops[inst.words[1]] = inst.op;
			if (inst.op == spv::OpTypePointer && inst.words.size() >= 4u) {
				ptr_storage[inst.words[1]] = inst.words[2];
				if (inst.words[2] == spv::StorageClassUniformConstant && type_ops[inst.words[3]] == spv::OpTypeImage) {
					uc_img_ptrs[inst.words[1]] = 1u;
				}
			}
		}
		bool   in_fn = false;
		size_t access_chains = 0, missing_nonuniform = 0;
		for (const auto& inst: insts) {
			if (inst.op == spv::OpFunction && inst.words.size() >= 3u) {
				in_fn = inst.words[2] == helper;
				continue;
			}
			if (!in_fn) continue;
			if (inst.op == spv::OpFunctionEnd) break;
			if (inst.op == spv::OpAccessChain && inst.words.size() >= 4u && uc_img_ptrs[inst.words[1]] != 0u) {
				++access_chains;
				if (!nonuniform[inst.words[2]]) ++missing_nonuniform;
			}
		}
		Check(access_chains > 0u && missing_nonuniform == 0u,
		      "image heap nonuniform: OpAccessChain into image descriptor array is decorated NonUniform");
	}
}

void CheckLiveFormattedOutliningWaveSplitWithLds() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 32;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	info.lds_size_dwords    = 256;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code {
	    0x34020082u,
	    0x7d040080u,
	    0xbe90246au,
	    0xbf840009u,
	    0xe00c1000u, 0x80000201u,
	    0xe00c1010u, 0x80000601u,
	    0xbf8c0000u,
	    0x4a040506u,
	    0xd8340000u, 0x00000201u,
	    0xbf8cc07fu,
	    0x88fe106au,
	    0xe01c1000u, 0x80010201u,
	    0xbf810000u,
	};
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x51a8u;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan       = IR::ExtractResourcePlan(translated.program);
	std::array<uint32_t, 16> user {};
	user[0] = static_cast<uint32_t>(TextureA);
	user[1] = static_cast<uint32_t>(TextureA >> 32u) & 0xffffu;
	user[2] = 512u;
	user[3] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	user[4] = static_cast<uint32_t>(TextureB);
	user[5] = static_cast<uint32_t>(TextureB >> 32u) & 0xffffu;
	user[6] = 512u;
	user[7] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	const IR::SrtRuntime       runtime {.user_data = user, .runtime_compute_buffer_addresses = true};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "live formatted wave-split with LDS: runtime compute buffer materializes");
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	Check(!compiled.spirv.empty(), "live formatted wave-split with LDS: compiles");
	if (compiled.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(compiled.spirv, valid);
	Check(valid, "live formatted wave-split with LDS: validates: " + messages);
	const auto insts           = Parse(compiled.spirv);
	const auto names           = FunctionNames(insts);
	uint32_t   load_fn         = 0;
	for (const auto& [id, name]: names) {
		if (name.starts_with("load_live_formatted_")) load_fn = id;
	}
	bool has_subgroup_id = false;
	bool has_helper_call = false;
	for (const auto& inst: insts) {
		if (inst.op == spv::OpDecorate && inst.words.size() >= 4u &&
		    inst.words[2] == spv::DecorationBuiltIn && inst.words[3] == spv::BuiltInSubgroupId) {
			has_subgroup_id = true;
		}
		if (inst.op == spv::OpFunctionCall && inst.words.size() >= 4u && inst.words[3] == load_fn) {
			has_helper_call = true;
		}
	}
	Check(load_fn != 0u && has_helper_call,
	      "live formatted wave-split with LDS: emits and calls load_live_formatted");
	Check(has_subgroup_id, "live formatted wave-split with LDS: splits across subgroups");
}

void CheckDirectImageNoCoordHoist() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code {0x7e020280u, 0xf0001f08u, 0x00000200u, 0xbf8c3f70u,
	                                  0xe0780000u, 0x80020200u, 0xbf810000u};
	std::vector<uint32_t> user(16, 0u);
	const auto            tex = MakeTexture(TextureA, Format8888);
	std::ranges::copy(tex, user.begin());
	user[8]  = static_cast<uint32_t>(TextureB);
	user[9]  = static_cast<uint32_t>(TextureB >> 32u) & 0xffffu;
	user[10] = 512u;
	user[11] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x51a9u;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = user;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	Check(translated.program.info.images.size() == 1u &&
	          translated.program.info.images.front().indirect_resources.empty(),
	      "direct image no coord hoist: direct single-arm image");
	IR::ResourceSpecialization specialization;
	specialization.images.resize(translated.program.info.images.size());
	specialization.buffers.resize(translated.program.info.buffers.size());
	if (!specialization.images.empty()) {
		specialization.images[0].dimension     = Recompiler::Decoder::ImageDimension::Dim2D;
		specialization.images[0].numeric_class = Prospero::TextureNumericClass::Float;
	}
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	Check(!compiled.spirv.empty(), "direct image no coord hoist: compiles");
	if (compiled.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(compiled.spirv, valid);
	Check(valid, "direct image no coord hoist: validates: " + messages);
	const auto insts = Parse(compiled.spirv);
	std::map<uint32_t, uint32_t> type_ops;
	for (const auto& inst: insts) {
		if (inst.op == spv::OpTypeImage && inst.words.size() >= 2u) type_ops[inst.words[1]] = inst.op;
	}
	uint32_t main_fn = 0;
	for (const auto& inst: insts) {
		if (inst.op == spv::OpEntryPoint && inst.words.size() >= 3u) {
			main_fn = inst.words[2];
			break;
		}
	}
	Check(main_fn != 0u, "direct image no coord hoist: entry point found");
	bool                       in_main = false;
	std::map<uint32_t, size_t> def_idx;
	size_t                     img_load_idx = SIZE_MAX, coord_idx = SIZE_MAX;
	for (size_t i = 0; i < insts.size(); ++i) {
		const auto& inst = insts[i];
		if (inst.op == spv::OpFunction && inst.words.size() >= 3u) {
			in_main = inst.words[2] == main_fn;
			continue;
		}
		if (!in_main) continue;
		if (inst.op == spv::OpFunctionEnd) break;
		if (inst.op == spv::OpLoad && inst.words.size() >= 4u && type_ops[inst.words[1]] == spv::OpTypeImage &&
		    img_load_idx == SIZE_MAX) {
			img_load_idx = i;
		}
		if ((inst.op == spv::OpCompositeConstruct || inst.op == spv::OpBitcast || inst.op == spv::OpVectorShuffle) &&
		    inst.words.size() >= 3u) {
			def_idx[inst.words[2]] = i;
		}
		if (inst.op == spv::OpImageFetch && inst.words.size() >= 5u) {
			if (const auto it = def_idx.find(inst.words[4]); it != def_idx.end()) {
				coord_idx = it->second;
			}
		}
	}
	Check(img_load_idx != SIZE_MAX && coord_idx != SIZE_MAX && img_load_idx < coord_idx,
	      "direct image no coord hoist: image OpLoad precedes coord construction");
}

void CheckForwardingDoesNotMergeMutableHelperCalls() {
	enum class Mode {
		StoreBetween,
		BarrierBetween,
		VolatileLoad,
		CoherentBuffer,
		PureReadOnly,
	};
	auto build_module = [](Mode mode) {
		std::vector<uint32_t> words {spv::MagicNumber, 0x00010300u, 0u, 42u, 0u};
		auto emit = [&](uint32_t op, std::initializer_list<uint32_t> ops) {
			words.push_back((static_cast<uint32_t>(ops.size() + 1u) << spv::WordCountShift) | op);
			words.insert(words.end(), ops.begin(), ops.end());
		};
		const uint32_t t_void = 1, t_u32 = 2, t_rt = 3, t_blk = 4, t_ptr_sb_blk = 5, t_ptr_sb_u32 = 6;
		const uint32_t t_ptr_priv_u32 = 7, t_fn_main = 8, t_fn_read = 9;
		const uint32_t c0 = 10, c1 = 11, c2 = 12;
		const uint32_t v_buf = 13, v_priv = 14;
		const uint32_t f_main = 15, l_main = 16, f_read = 17, p_idx = 18, l_read = 19;
		const uint32_t r_ptr = 20, r_val = 21;
		const uint32_t m_a = 22, m_b = 23, m_sum = 24, m_sptr = 25;

		emit(spv::OpCapability, {spv::CapabilityShader});
		emit(spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
		emit(spv::OpEntryPoint, {spv::ExecutionModelGLCompute, f_main, 0x6e69616du, 0u});
		emit(spv::OpExecutionMode, {f_main, spv::ExecutionModeLocalSize, 1u, 1u, 1u});
		emit(spv::OpDecorate, {t_rt, spv::DecorationArrayStride, 4u});
		emit(spv::OpMemberDecorate, {t_blk, 0u, spv::DecorationOffset, 0u});
		emit(spv::OpDecorate, {t_blk, spv::DecorationBlock});
		emit(spv::OpDecorate, {v_buf, spv::DecorationDescriptorSet, 0u});
		emit(spv::OpDecorate, {v_buf, spv::DecorationBinding, 0u});
		if (mode == Mode::CoherentBuffer) {
			emit(spv::OpDecorate, {v_buf, spv::DecorationCoherent});
		}
		emit(spv::OpTypeVoid, {t_void});
		emit(spv::OpTypeInt, {t_u32, 32u, 0u});
		emit(spv::OpTypeRuntimeArray, {t_rt, t_u32});
		emit(spv::OpTypeStruct, {t_blk, t_rt});
		emit(spv::OpTypePointer, {t_ptr_sb_blk, spv::StorageClassStorageBuffer, t_blk});
		emit(spv::OpTypePointer, {t_ptr_sb_u32, spv::StorageClassStorageBuffer, t_u32});
		emit(spv::OpTypePointer, {t_ptr_priv_u32, spv::StorageClassPrivate, t_u32});
		emit(spv::OpTypeFunction, {t_fn_main, t_void});
		emit(spv::OpTypeFunction, {t_fn_read, t_u32, t_u32});
		emit(spv::OpConstant, {t_u32, c0, 0u});
		emit(spv::OpConstant, {t_u32, c1, 1u});
		emit(spv::OpConstant, {t_u32, c2, 2u});
		emit(spv::OpVariable, {t_ptr_sb_blk, v_buf, spv::StorageClassStorageBuffer});
		emit(spv::OpVariable, {t_ptr_priv_u32, v_priv, spv::StorageClassPrivate});

		emit(spv::OpFunction, {t_u32, f_read, spv::FunctionControlMaskNone, t_fn_read});
		emit(spv::OpFunctionParameter, {t_u32, p_idx});
		emit(spv::OpLabel, {l_read});
		emit(spv::OpAccessChain, {t_ptr_sb_u32, r_ptr, v_buf, c0, p_idx});
		if (mode == Mode::VolatileLoad) {
			emit(spv::OpLoad, {t_u32, r_val, r_ptr, spv::MemoryAccessVolatileMask});
		} else {
			emit(spv::OpLoad, {t_u32, r_val, r_ptr});
		}
		emit(spv::OpReturnValue, {r_val});
		emit(spv::OpFunctionEnd, {});

		emit(spv::OpFunction, {t_void, f_main, spv::FunctionControlMaskNone, t_fn_main});
		emit(spv::OpLabel, {l_main});
		emit(spv::OpFunctionCall, {t_u32, m_a, f_read, c0});
		if (mode == Mode::StoreBetween) {
			emit(spv::OpAccessChain, {t_ptr_sb_u32, m_sptr, v_buf, c0, c0});
			emit(spv::OpStore, {m_sptr, c1});
		} else if (mode == Mode::BarrierBetween) {
			emit(spv::OpControlBarrier, {c2, c2, c0});
		}
		emit(spv::OpFunctionCall, {t_u32, m_b, f_read, c0});
		emit(spv::OpIAdd, {t_u32, m_sum, m_a, m_b});
		emit(spv::OpStore, {v_priv, m_sum});
		emit(spv::OpReturn, {});
		emit(spv::OpFunctionEnd, {});
		return std::pair {words, f_main};
	};

	const struct {
		Mode        mode;
		size_t      expected_calls;
		const char* label;
	} cases[] {
	    {Mode::StoreBetween, 2u, "forwarding mutable helper: OpStore prevents GVN merge"},
	    {Mode::BarrierBetween, 2u, "forwarding mutable helper: OpControlBarrier prevents GVN merge"},
	    {Mode::VolatileLoad, 2u, "forwarding mutable helper: Volatile OpLoad prevents GVN merge"},
	    {Mode::CoherentBuffer, 2u, "forwarding mutable helper: Coherent buffer prevents GVN merge"},
	    {Mode::PureReadOnly, 1u, "forwarding mutable helper: read-only non-coherent helper still merges"},
	};
	for (const auto& entry: cases) {
		auto [module, main_fn] = build_module(entry.mode);
		Recompiler::Spirv::ForwardMaskedSelects(module, 0u, 0u);
		bool       valid    = false;
		const auto messages = ValidationMessages(module, valid);
		Check(valid, std::string(entry.label) + ": validates: " + messages);
		const auto insts = Parse(module);
		Check(CountOpInFunction(insts, main_fn, spv::OpFunctionCall) == entry.expected_calls, entry.label);
	}
}

void CheckLiveFormattedOutliningStoreBeforeLoadSameBinding() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> plan_user_data(16, 0u);
	const std::vector<uint32_t> code {
	    0x34020082u,
	    0xe01c1000u, 0x80000201u,
	    0xe01c1010u, 0x80000601u,
	    0xbf8c0000u,
	    0xe00c1020u, 0x80000a01u,
	    0xe00c1030u, 0x80000e01u,
	    0xe0101040u, 0x80001201u,
	    0xbf8c0000u,
	    0xe01c1050u, 0x80010a01u,
	    0xe01c1060u, 0x80010e01u,
	    0xe01c1070u, 0x80011201u,
	    0xbf810000u,
	};
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x51a3u;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = plan_user_data;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan       = IR::ExtractResourcePlan(translated.program);
	std::array<uint32_t, 16> user {};
	user[0] = static_cast<uint32_t>(TextureA);
	user[1] = static_cast<uint32_t>(TextureA >> 32u) & 0xffffu;
	user[2] = 512u;
	user[3] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	user[4] = static_cast<uint32_t>(TextureB);
	user[5] = static_cast<uint32_t>(TextureB >> 32u) & 0xffffu;
	user[6] = 512u;
	user[7] = 0xfacu | (Format8888 << 12u) | (1u << 24u) | (3u << 28u);
	const IR::SrtRuntime       runtime {.user_data = user, .runtime_compute_buffer_addresses = true};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "live formatted store before load same binding: runtime compute buffer materializes");
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	Check(!compiled.spirv.empty(), "live formatted store before load same binding: the module compiles");
	if (compiled.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(compiled.spirv, valid);
	Check(valid, "live formatted store before load same binding: the module validates: " + messages);
	const auto instructions = Parse(compiled.spirv);
	uint32_t   load_helper  = 0;
	std::vector<uint32_t> store_helpers;
	for (const auto& inst: instructions) {
		if (inst.op != spv::OpName || inst.words.size() < 3u) continue;
		const auto name = ReadSpirvString(inst.words.subspan(2u));
		if (name.starts_with("load_live_formatted_")) load_helper = inst.words[1];
		if (name.starts_with("store_live_formatted_")) store_helpers.push_back(inst.words[1]);
	}
	Check(load_helper != 0u, "live formatted store before load same binding: emits shared load helper");
	Check(!store_helpers.empty(), "live formatted store before load same binding: emits shared store helper");
	size_t load_calls  = 0;
	std::map<uint32_t, size_t> store_calls_by_helper;
	bool   zero_id     = false;
	for (const auto& inst: instructions) {
		if (inst.op == spv::OpFunctionCall && inst.words.size() >= 4u) {
			if (inst.words[3] == load_helper) ++load_calls;
			if (std::ranges::find(store_helpers, inst.words[3]) != store_helpers.end()) {
				++store_calls_by_helper[inst.words[3]];
			}
			for (size_t w = 3u; w < inst.words.size(); ++w) {
				if (inst.words[w] == 0u) zero_id = true;
			}
		}
		if (inst.op == spv::OpCompositeConstruct && inst.words.size() >= 4u) {
			for (size_t w = 3u; w < inst.words.size(); ++w) {
				if (inst.words[w] == 0u) zero_id = true;
			}
		}
	}
	const bool has_two_store_calls = std::ranges::any_of(
	    store_calls_by_helper, [](const auto& entry) { return entry.second == 2u; });
	Check(has_two_store_calls, "live formatted store before load same binding: calls store helper 2 times");
	Check(load_calls == 2u, "live formatted store before load same binding: calls load helper 2 times");
	Check(!zero_id, "live formatted store before load same binding: no 0u operand IDs");
	std::printf("%s: live formatted store before load same binding: store_helpers=%zu load_calls=%zu words=%zu\n",
	            g_name, store_helpers.size(), load_calls, compiled.spirv.size());
}

void CheckDirectImageHeapEntryPreload() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> code {
	    0x7e020280u,
	    0x7e040281u,
	    0x7e060282u,
	    0xf0001f08u, 0x00000801u,
	    0xf0001f08u, 0x00000c02u,
	    0xf0001f08u, 0x00001003u,
	    0xbf8c3f70u,
	    0x3a08090cu,
	    0x3a080910u,
	    0xe0780000u, 0x80020800u,
	    0xbf810000u,
	};
	std::vector<uint32_t> user(16, 0u);
	const auto            tex = MakeTexture(TextureA, Format8888);
	std::ranges::copy(tex, user.begin());
	user[8]  = static_cast<uint32_t>(TextureB);
	user[9]  = static_cast<uint32_t>(TextureB >> 32u) & 0xffffu;
	user[10] = 512u;
	user[11] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x51bau;
	options.dump_ir            = false;
	options.emit_debug_info    = true;
	options.user_data          = user;
	options.input_info.compute = &info;
	options.generic_graphics   = true;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	IR::ResourceSpecialization specialization;
	plan.stage = ShaderType::Pixel;
	const char* reason = nullptr;
	const bool  accepted = IR::GenericGraphicsShape(plan, specialization, &reason);
	plan.stage = ShaderType::Compute;
	Check(accepted, std::string("direct image heap preload: generic shape accepted: ") + (reason ? reason : ""));
	if (!accepted) return;
	Check(!specialization.images.empty() && specialization.images.front().heap,
	      "direct image heap preload: image specialized on heap");
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	Check(!compiled.spirv.empty(), "direct image heap preload: compiles");
	if (compiled.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = ValidationMessages(compiled.spirv, valid);
	Check(valid, "direct image heap preload: validates: " + messages);
	const auto insts = Parse(compiled.spirv);
	uint32_t   const_4 = 0, const_2 = 0;
	for (const auto& inst: insts) {
		if (inst.op == spv::OpConstant && inst.words.size() == 4u) {
			if (inst.words[3] == 4u) const_4 = inst.words[2];
			if (inst.words[3] == 2u) const_2 = inst.words[2];
		}
	}
	size_t ptr_convs = 0, c4_shifts = 0, fetches = 0;
	for (const auto& inst: insts) {
		if (inst.op == spv::OpConvertUToPtr) ++ptr_convs;
		if (inst.op == spv::OpImageFetch) ++fetches;
		if (inst.op == spv::OpShiftRightLogical && inst.words.size() >= 5u &&
		    const_4 != 0u && const_2 != 0u && inst.words[3] == const_4 && inst.words[4] == const_2) {
			++c4_shifts;
		}
	}
	Check(fetches >= 3u, "direct image heap preload: emits all 3 ImageRead fetches");
	Check(ptr_convs == 4u,
	      "direct image heap preload: 3 guarded ImageReads share 1 preloaded BDA entry (plus 3 dispatch extents)");
	Check(c4_shifts == 0u, "direct image heap preload: constant 4 >> 2 shift folded away");
	std::printf("%s: direct image heap preload: fetches=%zu ptr_convs=%zu c4_shifts=%zu words=%zu\n",
	            g_name, fetches, ptr_convs, c4_shifts, compiled.spirv.size());
}

void CheckDirectImageHeapUniformIndexing() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> code {
	    0x7e020280u,
	    0x7e040281u,
	    0x7e060282u,
	    0xf0001f08u, 0x00000801u,
	    0xf0380f08u, 0x00000c01u,
	    0xf09c0f08u, 0x00601001u,
	    0xbf8c3f70u,
	    0x4a10110cu,
	    0x4a101110u,
	    0xe0780000u, 0x80020800u,
	    0xbf810000u,
	};
	std::vector<uint32_t> user(16, 0u);
	const auto            tex = MakeTexture(TextureA, Format8888);
	std::ranges::copy(tex, user.begin());
	user[8]  = static_cast<uint32_t>(TextureB);
	user[9]  = static_cast<uint32_t>(TextureB >> 32u) & 0xffffu;
	user[10] = 512u;
	user[11] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	for (const bool dynamic_sampler: {false, true}) {
		const std::vector<uint32_t> dynamic_sampler_pixel {
		    0x7e080f02u, 0x36080881u, 0xbea0047eu, 0xbe8e147eu, 0xd760000cu, 0x00001d04u, 0xd4c2001cu, 0x0002080cu,
		    0xbe9e241cu, 0x98a30d0cu, 0xf4200884u, 0x46000080u, 0xf42008c4u, 0x46000040u, 0xbf8cc07fu, 0x8f228422u,
		    0x8f238523u, 0xf4280600u, 0x44000000u, 0xf42c0402u, 0x46000000u, 0xbf8cc07fu, 0xf0800f08u, 0x00c40802u,
		    0xbf8c3f70u, 0x89fe1e7eu, 0xbf89ffe8u, 0xbefe0420u, 0xf800180fu, 0x0b0a0908u, 0xbf810000u,
		};
		ShaderPixelInputInfo pixel {};
		pixel.target_output_mode[0] = 1;
		Recompiler::CompileOptions options;
		options.stage                       = dynamic_sampler ? ShaderType::Pixel : ShaderType::Compute;
		options.wave_size                   = 64;
		options.shader_hash                 = dynamic_sampler ? 0x51bcu : 0x51bbu;
		options.dump_ir                     = false;
		options.emit_debug_info             = true;
		options.user_data                   = user;
		if (dynamic_sampler) {
			options.input_info.pixel = &pixel;
		} else {
			options.input_info.compute = &info;
		}
		options.generic_graphics            = true;
		options.runtime_sampler_descriptors = false;
		const auto& words     = dynamic_sampler ? dynamic_sampler_pixel : code;
		const auto source     = Recompiler::PrepareShaderSource(words, options);
		auto       translated = Recompiler::TranslateProgram(source.decoded, options);
		auto       plan       = IR::ExtractResourcePlan(translated.program);
		if (dynamic_sampler && !plan.info.images.empty()) {
			plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor.reset();
			translated.program.descriptor_sources = plan.descriptor_sources;
		}
		IR::ResourceSpecialization specialization;
		const auto orig_stage = plan.stage;
		plan.stage            = ShaderType::Pixel;
		const char* reason    = nullptr;
		const bool  accepted  = IR::GenericGraphicsShape(plan, specialization, &reason);
		plan.stage            = orig_stage;
		Check(accepted, std::string("direct image heap uniform: generic shape accepted: ") + (reason ? reason : ""));
		if (!accepted) continue;
		Check(!specialization.images.empty() && specialization.images.front().heap,
		      "direct image heap uniform: image specialized on heap");
		const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
		Check(!compiled.spirv.empty(), "direct image heap uniform: compiles");
		if (compiled.spirv.empty()) continue;
		bool       valid    = false;
		const auto messages = ValidationMessages(compiled.spirv, valid);
		Check(valid, "direct image heap uniform: validates: " + messages);
		const auto insts = Parse(compiled.spirv);
		std::map<uint32_t, bool>     nonuniform;
		std::map<uint32_t, uint32_t> type_ops;
		std::map<uint32_t, bool>     uc_img_ptrs;
		bool                         has_dyn_indexing_cap  = false;
		size_t                       nonuniform_count      = 0;
		size_t                       broadcast_first       = 0;
		size_t                       fetches               = 0;
		size_t                       queries               = 0;
		size_t                       samples               = 0;
		size_t                       img_access_nonuniform = 0;
		size_t                       sampled_nonuniform    = 0;
		for (const auto& inst: insts) {
			if (inst.op == spv::OpCapability && inst.words.size() >= 2u &&
			    inst.words[1] == spv::CapabilitySampledImageArrayDynamicIndexing) {
				has_dyn_indexing_cap = true;
			}
			if (inst.op == spv::OpDecorate && inst.words.size() >= 3u &&
			    inst.words[2] == spv::DecorationNonUniform) {
				nonuniform[inst.words[1]] = true;
				++nonuniform_count;
			}
			if (inst.op == spv::OpTypeImage && inst.words.size() >= 2u) type_ops[inst.words[1]] = inst.op;
			if (inst.op == spv::OpTypePointer && inst.words.size() >= 4u &&
			    inst.words[2] == spv::StorageClassUniformConstant && type_ops[inst.words[3]] == spv::OpTypeImage) {
				uc_img_ptrs[inst.words[1]] = true;
			}
			if (inst.op == spv::OpGroupNonUniformBroadcastFirst) ++broadcast_first;
			if (inst.op == spv::OpImageFetch) ++fetches;
			if (inst.op == spv::OpImageQuerySizeLod) ++queries;
			if (inst.op == spv::OpImageSampleExplicitLod || inst.op == spv::OpImageSampleImplicitLod) ++samples;
		}
		for (const auto& inst: insts) {
			if (inst.op == spv::OpAccessChain && inst.words.size() >= 4u && uc_img_ptrs[inst.words[1]] &&
			    nonuniform[inst.words[2]]) {
				++img_access_nonuniform;
			}
			if (inst.op == spv::OpSampledImage && inst.words.size() >= 5u && nonuniform[inst.words[2]]) {
				++sampled_nonuniform;
			}
		}
		Check(has_dyn_indexing_cap, "direct image heap uniform: declares SampledImageArrayDynamicIndexing");
		Check(samples >= 1u, "direct image heap uniform: emits sample");
		Check(broadcast_first == 0u,
		      "direct image heap uniform: skips subgroup ballot loop on direct heap query");
		Check(img_access_nonuniform == 0u,
		      "direct image heap uniform: image descriptor access stays uniform");
		if (!dynamic_sampler) {
			Check(fetches >= 1u && queries >= 1u, "direct image heap uniform: emits fetch and query");
			Check(nonuniform_count == 0u,
			      "direct image heap uniform: static sampler emits zero NonUniform decorations");
		} else {
			Check(sampled_nonuniform >= 1u,
			      "direct image heap uniform: runtime sampler keeps NonUniform on OpSampledImage");
		}
		std::printf("%s: direct image heap uniform (dynamic_sampler=%d): fetches=%zu queries=%zu samples=%zu nonuniform=%zu broadcast=%zu\n",
		            g_name, dynamic_sampler ? 1 : 0, fetches, queries, samples, nonuniform_count, broadcast_first);
	}
}

}

int main() {
	try {
		ShaderInit();
		CheckModule(Compile(64u), "wave64 on 64 lanes");
		CheckModule(Compile(32u), "wave64 on 32 lanes");
		CheckGenericHeap(CompileGenericHeap());
		CheckBoundedTableDrops();
		for (const uint32_t entries: {300u, 2047u}) CheckGenericTable(CompileGenericTable(entries), entries);
		CheckPixelTable(Recompiler::Decoder::ImageDimension::Dim2D, "2D");
		CheckPixelTable(Recompiler::Decoder::ImageDimension::Dim1D, "1D");
		CheckPixelTable(Recompiler::Decoder::ImageDimension::Dim3D, "3D");
		CheckPixelTableLod();
		CheckTableDegamma();
		CheckTablePlaceholder();
		CheckLiveFormattedComputeDecoder();
		CheckBranchlessRobustRawLoad();
		CheckLiveFormattedOutlining();
		CheckImageHeapOutlining();
		CheckLiveFormattedOutliningDualLane();
		CheckImageHeapOutliningD16();
		CheckImageHeapOutliningWaveSplit();
		CheckLiveFormattedOutliningControlAndSetup();
		CheckImageHeapNonUniformAndNoSubgroupInHelper();
		CheckLiveFormattedOutliningWaveSplitWithLds();
		CheckDirectImageNoCoordHoist();
		CheckForwardingDoesNotMergeMutableHelperCalls();
		CheckLiveFormattedOutliningStoreBeforeLoadSameBinding();
		CheckDirectImageHeapEntryPreload();
		CheckDirectImageHeapUniformIndexing();
	} catch (const std::exception& error) {
		Check(false, std::string("stopped: ") + error.what());
	}
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %d failure(s)\n", g_name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", g_name);
	return 0;
}
