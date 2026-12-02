#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderCompiler.h"

#include <spirv-tools/libspirv.hpp>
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
	size_t                       uint_images = 0, sint_images = 0, float_images = 0, six_way = 0;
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
		if (inst.op == spv::OpSwitch && (inst.words.size() - 3u) / 2u >= 5u) ++six_way;
	}
	Check(float_images != 0u && uint_images != 0u && sint_images != 0u,
	      "generic heap: float, uint and sint heap images are declared for the fixed kinds");
	Check(six_way != 0u, "generic heap: the access switches over the six fixed arms");
	std::printf("%s: generic heap: %zu float, %zu uint and %zu sint image types, %zu six-way switches, %zu words\n", g_name,
	            float_images, uint_images, sint_images, six_way, spirv.size());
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
	std::printf("%s: live formatted decoder: %zu label(s), %zu switch(es), %zu branch(es), %zu words\n", g_name,
	            labels, switches, cond_branches, compiled.spirv.size());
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
		CheckTableDegamma();
		CheckTablePlaceholder();
		CheckLiveFormattedComputeDecoder();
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
