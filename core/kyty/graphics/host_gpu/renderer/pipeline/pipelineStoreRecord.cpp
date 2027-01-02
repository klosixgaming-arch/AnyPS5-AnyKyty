#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderDiagnostics.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreFormat.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLinkedStore.h"

#include "graphics/shader/recompiler/ShaderRecompiler.h"

#include <fmt/format.h>

#include <cstddef>
#include <cstring>
#include <istream>
#include <string>
#include <utility>

namespace Libs::Graphics {

namespace ShaderStoreFormat {
namespace {

constexpr bool StoredPipelineKeyLayout(uint32_t version) {
	switch (version) {
		case 1:
			return sizeof(PipelineRenderingState) == 44 && sizeof(PipelineVertexInputState) == 322 &&
#if defined(ANYPS5_KYTY)
			       sizeof(PipelineStaticParameters) == 122 && sizeof(GraphicsPipelineKey) == 520 &&
#else
			       sizeof(PipelineStaticParameters) == 118 && sizeof(GraphicsPipelineKey) == 516 &&
#endif
			       offsetof(GraphicsPipelineKey, rendering) == 32 && offsetof(GraphicsPipelineKey, vertex_input) == 76 &&
			       offsetof(GraphicsPipelineKey, static_params) == 398 &&
			       offsetof(PipelineStaticParameters, color_mask) == 17 &&
			       offsetof(PipelineStaticParameters, color_srcblend) == 54 &&
			       offsetof(PipelineStaticParameters, blend_enable) == 110;
		case 2:
		case 3:
			return sizeof(PipelineRenderingState) == 44 && sizeof(PipelineVertexInputState) == 322 &&
#if defined(ANYPS5_KYTY)
			       sizeof(PipelineStaticParameters) == 130 && sizeof(GraphicsPipelineKey) == 528 &&
			       offsetof(PipelineStaticParameters, mesh_layer_base) == 122 &&
#else
			       sizeof(PipelineStaticParameters) == 126 && sizeof(GraphicsPipelineKey) == 524 &&
			       offsetof(PipelineStaticParameters, mesh_layer_base) == 118 &&
#endif
			       offsetof(GraphicsPipelineKey, rendering) == 32 && offsetof(GraphicsPipelineKey, vertex_input) == 76 &&
			       offsetof(GraphicsPipelineKey, static_params) == 398 &&
			       offsetof(PipelineStaticParameters, color_mask) == 17 &&
			       offsetof(PipelineStaticParameters, color_srcblend) == 54 &&
			       offsetof(PipelineStaticParameters, blend_enable) == 110;
		default: return false;
	}
}

static_assert(StoredPipelineKeyLayout(ShaderStoreFormatVersion),
              "stored graphics pipeline keys changed their layout: bump ShaderStoreFormatVersion and give the new "
              "version its layout");

bool ValidTableModule(const ShaderProgramKey& key, uint32_t cursor, const ShaderModule& module,
                      std::span<const uint32_t> spirv, std::span<const uint32_t> plain_spirv) {
	using namespace ShaderRecompiler::IR;
	const auto valid_spirv = [](std::span<const uint32_t> words) {
		return words.size() >= 5 && words.front() == 0x07230203u;
	};
	const auto& info = module.info;
	const auto& layout = info.bindings;
	if ((key.stage != ShaderType::Vertex && key.stage != ShaderType::Pixel) ||
	    key.static_state.empty() || key.static_state.back() != TableShaderKeyMarker ||
	    key.guest_traversal || module.guest_traversal || module.bvh != ShaderBvh::None ||
	    !module.function_code.empty() || module.mesh_task ||
	    !info.table_mode || info.stage != key.stage || info.shader_hash != key.hash ||
	    layout.table_block_dwords != 2u || (layout.descriptor_mask >> layout.descriptor_counts.size()) != 0 ||
	    layout.push_data_start_dword != PushData::StartFor(cursor, layout.ShaderDataDwords()) ||
	    !valid_spirv(spirv) || (!plain_spirv.empty() && (key.stage != ShaderType::Pixel || !valid_spirv(plain_spirv)))) {
		return false;
	}
	Writer identity;
	IoAll(identity, key.stage, key.hash, key.user_data_count, key.static_state,
	      layout.push_data_start_dword, module.specialization);
	return !identity.failure.Failed() && XXH3_64bits(identity.bytes.data(), identity.bytes.size()) == module.id;
}

}

bool DecodeTableModuleRecord(ShaderRecompiler::IR::Reader& reader, ShaderProgramKey& key,
                             uint32_t& cursor, ShaderModule& module, std::vector<uint32_t>& spirv,
                             std::vector<uint32_t>& plain_spirv) {
	IoStoreTableModule(reader, key, cursor, module, spirv, plain_spirv);
	return reader.ok && reader.bytes.empty() && ValidTableModule(key, cursor, module, spirv, plain_spirv);
}

}

bool EncodeTableModuleRecord(const ShaderProgramKey& key, uint32_t cursor, const ShaderModule& module,
                             const std::vector<uint32_t>& spirv, const std::vector<uint32_t>& plain_spirv,
                             std::vector<uint8_t>& record) {
	using namespace ShaderStoreFormat;

	if (!ValidTableModule(key, cursor, module, spirv, plain_spirv)) return false;
	ShaderRecompiler::IR::Writer writer;
	ShaderRecompiler::IR::IoAll(writer, Record::TableModule);
	IoStoreTableModule(writer, key, cursor, module, spirv, plain_spirv);
	if (writer.failure.Failed()) {
		NoteStoreRefused(key.stage, key.hash, writer.failure);
		return false;
	}
	record = std::move(writer.bytes);
	return true;
}

bool ValidNativeGraphicsStages(const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages) {
	const auto serves = [](const ShaderModule* module, ShaderType stage, uint64_t id) {
		if (module == nullptr || id == 0 || module->id != id) return false;
		const auto& info = module->info;
		return info.stage == stage && info.table_mode && info.bindings.UsesPushData() &&
		       !info.has_address_writes && !info.info.uses_gds;
	};
	return serves(stages[0], ShaderType::Vertex, key.stage_ids[0]) &&
	       key.stage_ids[1] == 0 && key.stage_ids[2] == 0 && stages[1] == nullptr && stages[2] == nullptr &&
	       (key.stage_ids[3] == 0 ? stages[3] == nullptr : serves(stages[3], ShaderType::Pixel, key.stage_ids[3]));
}

bool EncodeModuleRecord(ShaderType stage, uint64_t hash, uint32_t user_data_count,
                        const std::vector<uint32_t>&              static_state,
                        const ShaderRecompiler::IR::ResourcePlan& plan, const ShaderModule& module,
                        const std::vector<uint32_t>& spirv, const std::vector<uint32_t>& plain_spirv,
                        std::vector<uint8_t>& record) {
	using ShaderRecompiler::IR::IoAll;
	using ShaderRecompiler::IR::Writer;
	using namespace ShaderStoreFormat;

	std::vector<uint8_t>                plan_bytes;
	ShaderRecompiler::IR::EncodeFailure failure;
	if (!ShaderRecompiler::IR::SaveResourcePlan(plan, plan_bytes, failure)) {
		NoteStoreRefused(stage, hash, failure);
		return false;
	}
	Writer writer;
	IoAll(writer, Record::Module, stage, hash, user_data_count, static_state, plan_bytes);
	IoStoreModuleInfo(writer, module);
	IoAll(writer, spirv, plain_spirv);
	IoRayTracingMode(writer, module);
	if (writer.failure.Failed()) {
		NoteStoreRefused(stage, hash, writer.failure);
		return false;
	}
	record = std::move(writer.bytes);
	return true;
}

namespace {

bool UnpackStoreFrame(std::span<const uint8_t> frame_bytes, const uint64_t* expected_checksum,
                      uint64_t& frame_checksum, std::vector<uint8_t>& raw) {
	using namespace ShaderStoreFormat;

	if (frame_bytes.size() < sizeof(Frame)) return false;
	Frame frame;
	std::memcpy(&frame, frame_bytes.data(), sizeof(frame));
	if (expected_checksum != nullptr && frame.checksum != *expected_checksum) return false;
	if (frame_bytes.size() - sizeof(frame) != frame.compressed_size) return false;
	frame_checksum = frame.checksum;
	return ShaderStoreFormat::DecodeShaderStoreFrame(frame, frame_bytes.subspan(sizeof(frame)), raw);
}

bool ReadStoreRawRecord(ShaderStoreFormat::Record type, ShaderRecompiler::IR::Reader& reader, DecodedStoreRecord& record,
                        std::vector<uint8_t>* plan_bytes, bool load_plan) {
	using ShaderRecompiler::IR::IoAll;
	using namespace ShaderStoreFormat;

	const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
	switch (type) {
		case Record::Module: {
			record.kind = StoreRecordKind::Module;
			std::vector<uint8_t> plan;
			IoStoreModule(reader, record.key, record.module, plan, record.spirv, record.plain_spirv);
			if (!complete()) return false;
			record.key.guest_traversal = record.module.guest_traversal;
			if (plan_bytes != nullptr) {
				*plan_bytes = plan;
			}
			if (load_plan) {
				record.plan_loaded = ShaderRecompiler::IR::LoadResourcePlan(plan, record.plan);
			}
			return true;
		}
		case Record::TableModule: {
			record.kind              = StoreRecordKind::TableModule;
			reader.allocation_budget = 64u << 20;
			return DecodeTableModuleRecord(reader, record.key, record.table_cursor, record.module, record.spirv,
			                               record.plain_spirv);
		}
		case Record::GraphicsPipeline:
		case Record::NativeGraphicsPipeline: {
			record.kind = type == Record::NativeGraphicsPipeline ? StoreRecordKind::NativeGraphicsPipeline
			                                                     : StoreRecordKind::GraphicsPipeline;
			reader.Raw(&record.pipeline, sizeof(record.pipeline));
			return complete();
		}
		case Record::TessellationLayout: {
			record.kind = StoreRecordKind::TessellationLayout;
			IoAll(reader, record.layout_key, record.layout);
			return complete();
		}
		default: return false;
	}
}

}

bool ReadStoreHeaderStamp(std::span<const uint8_t> bytes, uint64_t& stamp) {
	ShaderRecompiler::IR::Reader reader {bytes};
	ShaderRecompiler::IR::IoAll(reader, stamp);
	return reader.ok;
}

bool FormatStoreHeaderDiff(std::span<const uint8_t> stored_header, std::span<const uint8_t> expected_header,
                           std::string& diff) {
	uint64_t                         stored_stamp = 0, expected_stamp = 0;
	ShaderRecompiler::Spirv::Profile stored_profile {}, expected_profile {};
	uint32_t                         stored_limit = 0, expected_limit = 0;
	uint32_t                         stored_sg = 0, expected_sg = 0;
	uint32_t                         stored_csg = 0, expected_csg = 0;
	ShaderRecompiler::IR::Reader     stored_reader {stored_header};
	ShaderRecompiler::IR::Reader     expected_reader {expected_header};
	ShaderStoreFormat::IoStoreHeader(stored_reader, stored_stamp, stored_profile, stored_limit, stored_sg, stored_csg);
	ShaderStoreFormat::IoStoreHeader(expected_reader, expected_stamp, expected_profile, expected_limit, expected_sg,
	                                 expected_csg);
	if (!stored_reader.ok || !expected_reader.ok) return false;
	diff.clear();
	const auto check = [&](const char* name, auto a, auto b) {
		if (a == b) return;
		if (!diff.empty()) diff += ", ";
		diff += fmt::format("{} ({} -> {})", name, a, b);
	};
	check("ray_query", stored_profile.ray_query, expected_profile.ray_query);
	check("relaxed_float", stored_profile.relaxed_float, expected_profile.relaxed_float);
	check("lds_lane_sync", stored_profile.lds_lane_sync, expected_profile.lds_lane_sync);
	check("f32_product_no_contraction", stored_profile.f32_product_no_contraction,
	      expected_profile.f32_product_no_contraction);
	check("maintenance8", stored_profile.maintenance8, expected_profile.maintenance8);
	check("maximal_reconvergence", stored_profile.maximal_reconvergence, expected_profile.maximal_reconvergence);
	check("maximal_reconvergence_with_ray_query", stored_profile.maximal_reconvergence_with_ray_query,
	      expected_profile.maximal_reconvergence_with_ray_query);
	check("subgroup_extended_types", stored_profile.subgroup_extended_types, expected_profile.subgroup_extended_types);
	check("float_min_max", static_cast<uint32_t>(stored_profile.float_min_max),
	      static_cast<uint32_t>(expected_profile.float_min_max));
	check("native_float16", stored_profile.native_float16, expected_profile.native_float16);
	check("float16_rte", stored_profile.float16_rte, expected_profile.float16_rte);
	check("robust_buffer_access", stored_profile.robust_buffer_access, expected_profile.robust_buffer_access);
	check("select_guarded_loads", stored_profile.select_guarded_loads, expected_profile.select_guarded_loads);
	check("compute_derivative_quads", stored_profile.compute_derivative_quads,
	      expected_profile.compute_derivative_quads);
	check("compute_derivative_linear", stored_profile.compute_derivative_linear,
	      expected_profile.compute_derivative_linear);
	check("mesh_lds_padding", stored_profile.mesh_lds_padding, expected_profile.mesh_lds_padding);
	check("max_shared_memory", stored_limit, expected_limit);
	check("subgroup_size", stored_sg, expected_sg);
	check("compute_subgroup_size", stored_csg, expected_csg);
	return !diff.empty();
}

bool EncodeStoreFrame(std::span<const uint8_t> record, std::vector<uint8_t>& framed, uint64_t* checksum) {
	using ShaderStoreFormat::Frame;

	framed.resize(sizeof(Frame) + ZSTD_compressBound(record.size()));
	const auto size = ZSTD_compress(framed.data() + sizeof(Frame), framed.size() - sizeof(Frame),
	                                record.data(), record.size(), 3);
	if (ZSTD_isError(size)) {
		framed.clear();
		return false;
	}
	const Frame frame {.compressed_size = static_cast<uint32_t>(size),
	                   .raw_size        = static_cast<uint32_t>(record.size()),
	                   .checksum        = XXH3_64bits(framed.data() + sizeof(Frame), size)};
	std::memcpy(framed.data(), &frame, sizeof(frame));
	framed.resize(sizeof(Frame) + size);
	if (checksum != nullptr) *checksum = frame.checksum;
	return true;
}

bool NextStoreFrame(std::span<const uint8_t> bytes, std::span<const uint8_t>& frame, uint64_t* checksum) {
	using ShaderStoreFormat::Frame;

	if (bytes.size() < sizeof(Frame)) return false;
	Frame header;
	std::memcpy(&header, bytes.data(), sizeof(header));
	if (bytes.size() - sizeof(header) < header.compressed_size) return false;
	frame = bytes.first(sizeof(header) + header.compressed_size);
	if (checksum != nullptr) *checksum = header.checksum;
	return true;
}

bool EncodePipelineRecord(const GraphicsPipelineKey& key, bool native, std::vector<uint8_t>& record) {
	using namespace ShaderStoreFormat;

	ShaderRecompiler::IR::Writer writer;
	ShaderRecompiler::IR::IoAll(writer, native ? Record::NativeGraphicsPipeline : Record::GraphicsPipeline);
	writer.Raw(&key, sizeof(key));
	if (writer.failure.Failed()) return false;
	record = std::move(writer.bytes);
	return true;
}

bool EncodeLayoutRecord(uint64_t key, const ShaderTessellationInputInfo& layout, std::vector<uint8_t>& record) {
	using namespace ShaderStoreFormat;

	ShaderRecompiler::IR::Writer writer;
	ShaderRecompiler::IR::IoAll(writer, Record::TessellationLayout, key, layout);
	if (writer.failure.Failed()) return false;
	record = std::move(writer.bytes);
	return true;
}

bool EncodeStoreModuleMeta(const ShaderProgramKey& key, const ShaderModule& module,
                           std::span<const uint8_t> plan_bytes, std::vector<uint8_t>& meta) {
	ShaderRecompiler::IR::Writer writer;
	const std::vector<uint32_t>  empty_spirv;
	std::vector<uint8_t>         plan(plan_bytes.begin(), plan_bytes.end());
	auto                         meta_key    = key;
	auto                         meta_module = module;
	ShaderStoreFormat::IoStoreModule(writer, meta_key, meta_module, plan, empty_spirv, empty_spirv);
	if (writer.failure.Failed()) return false;
	meta = std::move(writer.bytes);
	return true;
}

bool DecodeStoreModuleMeta(std::span<const uint8_t> meta, bool load_plan, ShaderProgramKey& key,
                           ShaderModule& module, ShaderRecompiler::IR::ResourcePlan& plan,
                           bool& plan_loaded) {
	ShaderRecompiler::IR::Reader reader {meta};
	std::vector<uint8_t>         plan_bytes;
	std::vector<uint32_t>        empty_spirv;
	std::vector<uint32_t>        empty_plain;
	ShaderStoreFormat::IoStoreModule(reader, key, module, plan_bytes, empty_spirv, empty_plain);
	if (!reader.ok || !reader.bytes.empty()) return false;
	key.guest_traversal = module.guest_traversal;
	plan_loaded         = load_plan && ShaderRecompiler::IR::LoadResourcePlan(plan_bytes, plan);
	return true;
}

bool DecodeStoredSpirv(std::span<const uint8_t> frame_bytes, uint64_t checksum, bool plain,
                       std::vector<uint32_t>& spirv) {
	using ShaderRecompiler::IR::IoAll;
	using ShaderRecompiler::IR::Reader;
	using namespace ShaderStoreFormat;

	uint64_t             frame_checksum = 0;
	std::vector<uint8_t> raw;
	if (!UnpackStoreFrame(frame_bytes, &checksum, frame_checksum, raw)) return false;
	Reader reader {raw};
	Record type = Record::Module;
	IoAll(reader, type);
	if (!reader.ok || type != Record::Module) return false;
	ShaderProgramKey      key;
	ShaderModule          module;
	std::vector<uint8_t>  plan;
	std::vector<uint32_t> code;
	std::vector<uint32_t> plain_code;
	IoStoreModule(reader, key, module, plan, code, plain_code);
	if (!reader.ok || !reader.bytes.empty()) return false;
	spirv = std::move(plain ? plain_code : code);
	return !spirv.empty();
}

bool DecodeStoreRawRecord(std::span<const uint8_t> raw, DecodedStoreRecord& record,
                          std::vector<uint8_t>* plan_bytes, bool load_plan) {
	ShaderRecompiler::IR::Reader reader {raw};
	ShaderStoreFormat::Record    type = ShaderStoreFormat::Record::Module;
	ShaderRecompiler::IR::IoAll(reader, type);
	if (!reader.ok) return false;
	return ReadStoreRawRecord(type, reader, record, plan_bytes, load_plan);
}

bool DecodeStoreRecord(std::span<const uint8_t> frame_bytes, DecodedStoreRecord& record,
                       std::vector<uint8_t>* plan_bytes) {
	std::vector<uint8_t> raw;
	if (!UnpackStoreFrame(frame_bytes, nullptr, record.checksum, raw)) return false;
	return DecodeStoreRawRecord(raw, record, plan_bytes, true);
}

#if defined(ANYPS5_KYTY)
bool LinkedComputeStore::Read(std::istream& input, std::span<const uint8_t> header) {
	using namespace ShaderStoreFormat;
	using namespace ShaderRecompiler::IR;
	const auto read = [&](void* data, size_t size) {
		return bool(input.read(static_cast<char*>(data), static_cast<std::streamsize>(size)));
	};
	std::array<char, 8> magic {};
	std::vector<uint8_t> profile(header.size());
	uint32_t count = 0;
	if (header.empty() || !read(magic.data(), magic.size()) || std::string_view(magic.data(), magic.size()) != "KYTYLCS1" ||
	    !read(profile.data(), profile.size()) || !std::ranges::equal(profile, header) || !read(&count, sizeof(count))) return false;
	decltype(m_entries) entries;
	uint64_t retained = 0;
	std::unordered_set<uint64_t> ids;
	std::vector<uint8_t> compressed, raw;
	size_t budget = 256u << 20;
	for (uint32_t i = 0; i < count; ++i) {
		Frame frame;
		if (!read(&frame, sizeof(frame)) || !frame.raw_size || frame.raw_size > (64u << 20) ||
		    frame.raw_size > budget || frame.compressed_size > ZSTD_compressBound(frame.raw_size)) return false;
		compressed.resize(frame.compressed_size);
		if (!read(compressed.data(), compressed.size()) || !DecodeShaderStoreFrame(frame, compressed, raw)) return false;
		Reader reader {.bytes = raw, .allocation_budget = std::min<size_t>(64u << 20, budget)};
		const auto initial_budget = reader.allocation_budget;
		Entry entry;
		auto& key = entry.key;
		auto& module = entry.module;
		std::vector<uint8_t> plan;
		std::vector<uint32_t> plain;
		IoAll(reader, entry.caller, module.function_code);
		IoStoreModule(reader, key, module, plan, entry.spirv, plain);
		if (!reader.ok || !reader.bytes.empty() || !plain.empty() || plan.empty() ||
		    entry.caller.empty() || module.function_code.empty() || key.stage != ShaderType::Compute ||
		    module.info.stage != key.stage || module.info.shader_hash != key.hash || module.info.table_mode ||
		    module.mesh_task || !module.vertex_formats.empty() || !module.rect_parameters.empty() ||
		    entry.spirv.size() < 5 || entry.spirv.front() != 0x07230203u ||
		    XXH3_64bits(entry.caller.data(), entry.caller.size() * sizeof(uint32_t)) != key.hash) return false;
		Writer inputs;
		IoAll(inputs, key.stage, key.hash, key.user_data_count, key.static_state,
		      module.info.bindings.push_data_start_dword, module.specialization);
		inputs.Raw(module.function_code.data(), module.function_code.size() * sizeof(uint32_t));
		if (module.bvh != ShaderBvh::None) {
			const auto digest = [](std::span<const uint32_t> words) { return XXH3_64bits(words.data(), words.size_bytes()); };
			IoAll(inputs, module.info, digest(entry.spirv), digest(plain));
			if (module.bvh_paths != 0) IoAll(inputs, module.bvh_paths);
		}
		if (inputs.failure.Failed() || XXH3_64bits(inputs.bytes.data(), inputs.bytes.size()) != module.id ||
		    !ids.insert(module.id).second) return false;
		budget -= std::max<size_t>(frame.raw_size, initial_budget - reader.allocation_budget);
		module.spirv_words = static_cast<uint32_t>(entry.spirv.size());
		retained += sizeof(Entry) + sizeof(uint32_t) * (entry.spirv.capacity() + entry.caller.capacity() +
		                                               module.function_code.capacity() + key.static_state.capacity());
		entries.emplace(key.hash, std::move(entry));
	}
	if (input.peek() != std::char_traits<char>::eof() || input.bad()) return false;
	m_entries.swap(entries);
	m_bytes.Set(retained);
	return true;
}

const LinkedComputeStore::Entry* LinkedComputeStore::Find(
    uint64_t hash, uint32_t user_data_count, std::span<const uint32_t> static_state,
    std::span<const uint32_t> caller, std::span<const uint32_t> functions,
    const ShaderRecompiler::IR::ResourceSpecialization& specialization, uint32_t cursor) const {
	const auto [first, last] = m_entries.equal_range(hash);
	for (auto it = first; it != last; ++it) {
		const auto& entry = it->second;
		const auto& layout = entry.module.info.bindings;
		if (entry.key.user_data_count == user_data_count && std::ranges::equal(entry.key.static_state, static_state) &&
		    std::ranges::equal(entry.caller, caller) && std::ranges::equal(entry.module.function_code, functions) &&
		    entry.module.specialization == specialization &&
		    layout.push_data_start_dword == ShaderRecompiler::IR::PushData::StartFor(cursor, layout.ShaderDataDwords())) return &entry;
	}
	return nullptr;
}

bool LoadStoredComputeModule(std::istream& input, std::span<const uint8_t> expected_header,
                             uint64_t id, ShaderModule& module, std::vector<uint32_t>& spirv,
                             std::string& error) {
	using ShaderRecompiler::IR::IoAll;
	using ShaderRecompiler::IR::Reader;
	using namespace ShaderStoreFormat;

	constexpr size_t MaxRecordBytes = 64u * 1024u * 1024u;
	const auto fail = [&](const char* message) {
		error = message;
		return false;
	};
	const auto read = [&](void* data, size_t size) {
		return bool(input.read(static_cast<char*>(data), static_cast<std::streamsize>(size)));
	};
	std::vector<uint8_t> header(expected_header.size());
	if (header.empty() || !read(header.data(), header.size()) || !std::ranges::equal(header, expected_header)) {
		return fail("shader store is unreadable or incompatible with this Kyty build and device");
	}
	std::vector<uint8_t> compressed, raw;
	ShaderModule selected;
	std::vector<uint32_t> selected_spirv;
	std::unordered_set<uint32_t> selected_modes;
	while (input.peek() != std::char_traits<char>::eof()) {
		Frame frame;
		if (!read(&frame, sizeof(frame)) || frame.raw_size > MaxRecordBytes ||
		    frame.compressed_size > ZSTD_compressBound(MaxRecordBytes)) {
			return fail("invalid shader store frame size");
		}
		compressed.resize(frame.compressed_size);
		if (!read(compressed.data(), compressed.size()) || !DecodeShaderStoreFrame(frame, compressed, raw)) {
			return fail("invalid or incomplete shader store frame");
		}
		Reader reader {.bytes = raw, .allocation_budget = MaxRecordBytes};
		Record type {};
		IoAll(reader, type);
		if (!reader.ok || type > Record::NativeGraphicsPipeline) {
			return fail("invalid shader store record kind");
		}
		if (type != Record::Module) continue;
		ShaderStoreFormat::Key key;
		ShaderModule candidate;
		std::vector<uint8_t> plan;
		std::vector<uint32_t> words, plain;
		IoStoreModule(reader, key, candidate, plan, words, plain);
		if (!reader.ok || !reader.bytes.empty()) return fail("invalid shader store module record");
		if (candidate.id != id) continue;
		if (key.stage != ShaderType::Compute || candidate.info.stage != ShaderType::Compute) {
			return fail("requested module is not a compute shader");
		}
		if (words.empty()) return fail("compute module has no SPIR-V");
		const auto mode = (candidate.rt_mode << 1u) | uint32_t {candidate.guest_traversal};
		const bool new_mode = selected_modes.insert(mode).second;
		if (!selected_spirv.empty()) {
			if (new_mode && candidate.bvh != ShaderBvh::None && candidate.bvh == selected.bvh && words == selected_spirv) continue;
			return fail("duplicate module ID in shader store");
		}
		selected = std::move(candidate);
		selected_spirv = std::move(words);
	}
	if (input.bad() || !input.eof()) return fail("could not finish reading the shader store");
	if (selected_spirv.empty()) return fail("compute module ID was not found in the shader store");
	selected.spirv_words = static_cast<uint32_t>(selected_spirv.size());
	module = std::move(selected);
	spirv = std::move(selected_spirv);
	return true;
}
#endif

}
