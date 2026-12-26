#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/pipeline/graphicsDefects.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLinkedStore.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreFormat.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace Libs::Graphics;
using namespace Libs::Graphics::ShaderRecompiler::IR;

constexpr uint32_t GarbageType = 0x9008a150u;

void Require(bool value, const char* what) {
    if (value) return;
    std::fprintf(stderr, "kyty_shim_shader_store_encode: %s\n", what);
    std::abort();
}

Value Corrupt(uint32_t type) {
    Value value;
    std::memcpy(&value, &type, sizeof(type));
    return value;
}

void Fill(ResourcePlan& plan, Value second) {
    auto& add = plan.value_storage.emplace_back(ValueOpcode::IAdd32);
    add.SetArg(0, Value(1u));
    add.SetArg(1, second);
    auto& multiply = plan.value_storage.emplace_back(ValueOpcode::IMul32);
    multiply.SetArg(0, Value(&add));
    multiply.SetArg(1, Value(7u));
}

void HealthyPlanRoundTrips() {
    ResourcePlan plan;
    Fill(plan, Value(2u));
    std::vector<uint8_t> bytes;
    EncodeFailure        failure;
    Require(SaveResourcePlan(plan, bytes, failure), "a healthy plan was refused");
    Require(!failure.Failed() && !bytes.empty(), "a healthy plan reported a failure or no bytes");
    ResourcePlan loaded;
    Require(DecodeResourcePlan(bytes, loaded), "a saved plan did not load back");
    Require(loaded.value_storage.size() == 2u, "the loaded plan lost instructions");
    const auto& add = loaded.value_storage.front();
    Require(add.GetOpcode() == ValueOpcode::IAdd32 && add.Arg(0) == Value(1u) && add.Arg(1) == Value(2u),
            "the loaded plan changed an operand");
    const auto& multiply = loaded.value_storage.back();
    Require(multiply.GetOpcode() == ValueOpcode::IMul32 && multiply.Arg(0) == Value(&loaded.value_storage.front()) &&
                multiply.Arg(1) == Value(7u),
            "the loaded plan changed an instruction reference");
    std::vector<uint8_t> roundTrip;
    Require(SaveResourcePlan(loaded, roundTrip, failure) && roundTrip == bytes, "the loaded plan encoded to different bytes");
}

void ImpossibleOperandRefusesThePlan() {
    ResourcePlan plan;
    Fill(plan, Corrupt(GarbageType));
    std::vector<uint8_t> bytes {1, 2, 3};
    EncodeFailure        failure;
    Require(!SaveResourcePlan(plan, bytes, failure), "a plan with an impossible operand was saved");
    Require(failure.reason == EncodeFailure::Reason::ValueType && failure.type == GarbageType,
            "the failure does not name the impossible value type");
    Require(failure.in_instruction && failure.opcode == ValueOpcode::IAdd32,
            "the failure does not name the opcode of the instruction holding the value");
    Require(bytes.empty(), "a refused plan left bytes behind");
}

void ImpossibleValueOutsideInstructionsRefusesThePlan() {
    ResourcePlan plan;
    Fill(plan, Value(2u));
    auto& source       = plan.descriptor_sources.emplace_back();
    source.dword_count = 1;
    source.dwords[0]   = Corrupt(GarbageType);
    std::vector<uint8_t> bytes;
    EncodeFailure        failure;
    Require(!SaveResourcePlan(plan, bytes, failure), "a plan with an impossible descriptor value was saved");
    Require(failure.reason == EncodeFailure::Reason::ValueType && failure.type == GarbageType &&
                !failure.in_instruction,
            "the failure does not say the value sits outside the instructions");
}

void InstructionOutsideThePlanRefusesThePlan() {
    Inst         outside(ValueOpcode::IAdd32);
    ResourcePlan plan;
    Fill(plan, Value(&outside));
    std::vector<uint8_t> bytes;
    EncodeFailure        failure;
    Require(!SaveResourcePlan(plan, bytes, failure), "a plan referring to a foreign instruction was saved");
    Require(failure.reason == EncodeFailure::Reason::UnknownInstruction && failure.in_instruction &&
                failure.opcode == ValueOpcode::IAdd32,
            "the failure does not describe the foreign instruction");
}

void RefusedPlanAbandonsTheStoreEntry() {
    const ShaderModule         module;
    const std::vector<uint32_t> state {1, 2, 3};
    const std::vector<uint32_t> spirv {0x07230203u, 0u};
    const std::vector<uint32_t> plain;

    ResourcePlan healthy;
    Fill(healthy, Value(2u));
    std::vector<uint8_t> record;
    Require(EncodeModuleRecord(ShaderType::Compute, 0x1111u, 4u, state, healthy, module, spirv, plain, record),
            "a healthy program was not encoded");
    Require(!record.empty(), "a healthy program produced an empty record");

    ResourcePlan broken;
    Fill(broken, Corrupt(GarbageType));
    std::vector<uint8_t> refused {9};
    Require(!EncodeModuleRecord(ShaderType::Compute, 0x2222u, 4u, state, broken, module, spirv, plain, refused),
            "a program with an impossible value was encoded");
    Require(refused.size() == 1u && refused.front() == 9u, "a refused program touched the record");
    Require(!EncodeModuleRecord(ShaderType::Compute, 0x2222u, 4u, state, broken, module, spirv, plain, refused),
            "a second encode of the same refused program was encoded");
    Require(!EncodeModuleRecord(ShaderType::Pixel, 0x3333u, 4u, state, broken, module, spirv, plain, refused),
            "a refused program of another hash was encoded");

    std::vector<uint8_t> after;
    Require(EncodeModuleRecord(ShaderType::Compute, 0x1111u, 4u, state, healthy, module, spirv, plain, after),
            "a healthy program was not encoded after a refusal");
    Require(after == record, "a refusal changed the encoding of the next program");
}

void GraphicsStageDataRoundTrips() {
    const auto vertex = PushData::GraphicsStageCursor(ShaderType::Vertex);
    const auto pixel = PushData::GraphicsStageCursor(ShaderType::Pixel);
    Require(PushData::GraphicsStageCursor(ShaderType::Mesh) == vertex &&
            PushData::GraphicsStageCursor(ShaderType::Local) == vertex, "pre-raster stage window changed");
    for (uint32_t size = 1; size <= PushData::DwordCount; ++size) {
        const auto v = PushData::StartFor(vertex, size);
        const auto p = PushData::StartFor(pixel, size);
        Require(v == PushData::NoStart || (v >= PushData::DrawDwordCount && v + size <= pixel),
                "vertex data overlaps draw or pixel data");
        Require(p == PushData::NoStart || (p == pixel && p + size <= PushData::DwordCount),
                "pixel data exceeds push constants");
    }
    Bindings layout;
    layout.memory_offset_dword = 2;
    layout.clip_plane_dwords = 12;
    layout.push_data_start_dword = PushData::StartFor(vertex, layout.ShaderDataDwords());
    Require(layout.ClipPlaneDword() == 2 && layout.push_data_start_dword == PushData::NoStart,
            "clip planes did not spill with their stage");
    Writer writer;
    Io(writer, layout);
    Reader reader {.bytes = writer.bytes};
    Bindings restored;
    Io(reader, restored);
    Require(reader.ok && reader.bytes.empty() && restored == layout, "stored clip-plane layout changed");
}

std::string StoreFrame(const std::vector<uint8_t>& raw) {
    std::string compressed(ZSTD_compressBound(raw.size()), '\0');
    const auto size = ZSTD_compress(compressed.data(), compressed.size(), raw.data(), raw.size(), 1);
    Require(!ZSTD_isError(size), "could not encode the synthetic store frame");
    compressed.resize(size);
    const ShaderStoreFormat::Frame header {static_cast<uint32_t>(size), static_cast<uint32_t>(raw.size()),
                                           XXH3_64bits(compressed.data(), size)};
    return std::string(reinterpret_cast<const char*>(&header), sizeof(header)) + compressed;
}

void StoredShaderDataLayoutRoundTrips() {
    Bindings layout;
    layout.descriptor_counts[static_cast<size_t>(DescriptorBindingKind::Buffers)] = 3;
    layout.memory_offset_dword = 2;
    layout.stride_count = 1;
    layout.format_count = 3;
    layout.image_bank_count = 2;
    layout.table_block_dwords = 4;
    layout.clip_plane_dwords = 8;
    layout.draw_word_count = 2;
    Writer writer;
    IoAll(writer, layout);
    Reader reader {writer.bytes};
    Bindings restored;
    IoAll(reader, restored);
    Require(reader.ok && reader.bytes.empty() && restored == layout && !restored.generic_graphics &&
                restored.ImageBankDword() == layout.ImageBankDword() && restored.TableBlockDword() == layout.TableBlockDword() &&
                restored.DrawWordDword() == layout.DrawWordDword() &&
                restored.ShaderDataDwords() == layout.ShaderDataDwords(),
            "a non-generic module lost the buffer formats, table positions or draw words of its shader data");
}

void LinkedComputeStoreServesStoredLayout() {
    using namespace ShaderStoreFormat;

    const std::vector<uint32_t> caller {0xbe803000u, 0xbf810000u};
    Key key {.stage = ShaderType::Compute, .hash = XXH3_64bits(caller.data(), caller.size() * sizeof(uint32_t)),
             .user_data_count = 4, .static_state = {5u}};
    ShaderModule module;
    module.function_code = {0xbf810000u};
    module.info.stage = ShaderType::Compute;
    module.info.shader_hash = key.hash;
    auto& layout = module.info.bindings;
    layout.memory_offset_dword = 28;
    layout.format_count = 4;
    layout.image_bank_count = 1;
    layout.push_data_start_dword = PushData::StartFor(0, layout.ShaderDataDwords());
    auto lost = layout;
    lost.format_count = lost.image_bank_count = 0;
    Require(layout.push_data_start_dword == PushData::NoStart && PushData::StartFor(0, lost.ShaderDataDwords()) == 0,
            "the linked fixture does not depend on its stored shader data layout");
    Writer identity;
    IoAll(identity, key.stage, key.hash, key.user_data_count, key.static_state, layout.push_data_start_dword,
          module.specialization);
    identity.Raw(module.function_code.data(), module.function_code.size() * sizeof(uint32_t));
    module.id = XXH3_64bits(identity.bytes.data(), identity.bytes.size());
    const std::vector<uint8_t>  plan {1};
    const std::vector<uint32_t> spirv {0x07230203u, 0x00010300u, 0u, 1u, 0u};
    const std::vector<uint32_t> plain;
    Writer record;
    IoAll(record, caller, module.function_code);
    IoStoreModule(record, key, module, plan, spirv, plain);
    Require(!record.failure.Failed(), "could not encode a linked compute module");
    const std::array<uint8_t, 3> header {4, 5, 6};
    const uint32_t count = 1;
    std::string contents = "KYTYLCS1";
    contents.append(reinterpret_cast<const char*>(header.data()), header.size());
    contents.append(reinterpret_cast<const char*>(&count), sizeof(count));
    contents += StoreFrame(record.bytes);
    std::istringstream stream(contents);
    LinkedComputeStore store;
    Require(store.Read(stream, header), "could not read the linked compute store");
    const auto* entry = store.Find(key.hash, key.user_data_count, key.static_state, caller, module.function_code,
                                   module.specialization, 0);
    Require(entry != nullptr && entry->module.id == module.id && entry->module.info.bindings == layout,
            "the linked compute store did not serve a module by the shader data layout it was built with");
}

void GenericStageDataRoundTrips() {
    Bindings layout;
    layout.stride_count = 3;
    layout.generic_graphics = true;
    layout.format_count = 2;
    layout.image_bank_count = 7;
    layout.clip_plane_dwords = 4;
    Writer writer;
    IoAll(writer, layout);
    Reader reader{writer.bytes};
    Bindings restored;
    IoAll(reader, restored);
    Require(reader.ok && reader.bytes.empty() && restored.generic_graphics && restored.stride_count == 3 &&
            restored.format_count == 2 && restored.image_bank_count == 7 &&
            restored.ClipPlaneDword() == layout.ClipPlaneDword() &&
            restored.ShaderDataDwords() == layout.ShaderDataDwords(), "generic stage ABI did not round trip");
    ResourcePlan plan;
    plan.resource_tracking_complete = true;
    plan.srt_plan_complete = true;
    plan.srt_user_data = 2;
    const std::array<uint32_t, 2> words{4, 7};
    SrtRuntime runtime{.user_data = words};
    ResourceSnapshot snapshot;
    snapshot.graphics_image_banks.push_back(1);
    snapshot.specialization_reads.emplace_back(0, 4);
    ResourceSpecialization live;
    live.images.emplace_back();
    Require(MaterializeGenericGraphics(plan, runtime, snapshot, live, {}) && live.images.empty() &&
            snapshot.graphics_image_banks.empty() && snapshot.specialization_reads.empty() &&
            std::ranges::equal(snapshot.user_data, words), "register-only stage retained an earlier draw");
    runtime.user_data = {};
    Require(!MaterializeGenericGraphics(plan, runtime, snapshot, live, {}), "missing stage registers were accepted");
}

void GenericSampledImageBanks() {
    ResourcePlan plan;
    plan.stage = ShaderType::Pixel;
    plan.resource_tracking_complete = true;
    plan.srt_plan_complete = true;
    plan.descriptor_sources.emplace_back();
    auto& image = plan.info.images.emplace_back();
    image.source = 0;
    image.resource_class = ImageResourceClass::Sampled;
    image.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
    ResourceSpecialization shape;
    Require(GenericGraphicsShape(plan, shape) && shape.images.size() == 3, "missing typed sampled image banks");
    for (size_t bank = 0; bank < shape.images.size(); ++bank) {
        ResourceSpecialization live;
        live.images.push_back(shape.images.front());
        live.images.front().indirect_root = ImageResource::NoIndirectImage;
        live.images.front().numeric_class = shape.images[bank].numeric_class;
        ResourceSnapshot snapshot;
        snapshot.images.resize(1);
        snapshot.images[0].dwords[0] = 9;
        Require(BindGenericGraphics(plan, snapshot, live, shape), "typed view refused");
        Require(snapshot.images.size() == 3 && snapshot.graphics_image_banks.size() == 1 &&
                snapshot.graphics_image_banks[0] == bank, "wrong per-draw bank");
        for (size_t i = 0; i < snapshot.images.size(); ++i)
            Require(snapshot.images[i].dwords[0] == (i == bank ? 9u : 0u), "descriptor bound to the wrong bank");
    }
}

void TableGraphicsModuleRoundTrips() {
    using namespace ShaderStoreFormat;

    const std::vector<uint32_t> spirv {0x07230203u, 0x00010300u, 0u, 1u, 0u};
    const std::vector<uint32_t> plain {0x07230203u, 0x00010300u, 0u, 2u, 0u};
    const std::vector<uint32_t> no_plain;
    for (const auto stage : {ShaderType::Vertex, ShaderType::Pixel}) {
        const ShaderProgramKey key {stage, 0x112233u, 4, {3, 9, TableShaderKeyMarker}};
        const auto cursor = PushData::GraphicsStageCursor(stage);
        const auto& plain_spirv = stage == ShaderType::Pixel ? plain : no_plain;
        ShaderModule module;
        module.info.stage = stage;
        module.info.shader_hash = key.hash;
        module.info.table_mode = true;
        auto& layout = module.info.bindings;
        layout.table_block_dwords = 2;
        layout.memory_offset_dword = 3;
        layout.format_count = 1;
        layout.image_bank_count = 2;
        layout.push_data_start_dword = PushData::StartFor(cursor, layout.ShaderDataDwords());
        auto& table = module.info.table_plan;
        table.slots.emplace_back().low = {TablePlan::Operand::Kind::UserData, 2};
        table.eval_ops.push_back({.opcode    = TablePlan::EvalOp::Opcode::LoadAddressU32,
                                  .a         = {TablePlan::Operand::Kind::UserData, 4},
                                  .b         = {TablePlan::Operand::Kind::UserData, 5},
                                  .c         = {TablePlan::Operand::Kind::Slot, 0},
                                  .immediate = 12});
        table.eval_ops.push_back({.opcode = TablePlan::EvalOp::Opcode::BitwiseOr32,
                                  .a      = {TablePlan::Operand::Kind::Eval, 0},
                                  .b      = {TablePlan::Operand::Kind::Immediate, 0x1000u}});
        table.eval_ops.push_back({.opcode = TablePlan::EvalOp::Opcode::ShiftLeftLogical32,
                                  .a      = {TablePlan::Operand::Kind::UserData, 6},
                                  .b      = {TablePlan::Operand::Kind::Immediate, 4u}});
        table.eval_ops.push_back({.opcode    = TablePlan::EvalOp::Opcode::ReadConstBuffer,
                                  .a         = {TablePlan::Operand::Kind::UserData, 7},
                                  .b         = {TablePlan::Operand::Kind::UserData, 8},
                                  .c         = {TablePlan::Operand::Kind::UserData, 9},
                                  .d         = {TablePlan::Operand::Kind::Eval, 2},
                                  .immediate = 4,
                                  .bounded   = true});
        table.buffers.push_back({{{TablePlan::Operand::Kind::Eval, 1},
                                  {TablePlan::Operand::Kind::Immediate, 0u},
                                  {TablePlan::Operand::Kind::Immediate, 4u},
                                  {TablePlan::Operand::Kind::Immediate, 0u}}});
        table.heap_images.push_back({.image_index        = 1u,
                                     .table_word_count   = 4u,
                                     .table_words        = {{{TablePlan::Operand::Kind::UserData, 10},
                                                             {TablePlan::Operand::Kind::UserData, 11},
                                                             {TablePlan::Operand::Kind::UserData, 12},
                                                             {TablePlan::Operand::Kind::UserData, 13}}},
                                     .table_offset       = 32u,
                                     .table_immediate    = 4u,
                                     .table_stride       = 8u,
                                     .table_record_bytes = 8u,
                                     .table_mask         = 0xffu,
                                     .table_maximum      = 63u,
                                     .has_table_maximum  = true,
                                     .table_scalar       = true,
                                     .table_array        = false,
                                     .byte_keys          = true});
        table.cpu.push_back(1);
        table.gpu.push_back(1);
        module.specialization.samplers.emplace_back().indirect_root = 2;
        if (stage == ShaderType::Vertex) module.vertex_formats.push_back(vk::Format::eR32G32Sfloat);
        Writer identity;
        IoAll(identity, key.stage, key.hash, key.user_data_count, key.static_state,
              layout.push_data_start_dword, module.specialization);
        module.id = XXH3_64bits(identity.bytes.data(), identity.bytes.size());

        std::vector<uint8_t> bytes;
        Require(EncodeTableModuleRecord(key, cursor, module, spirv, plain_spirv, bytes),
                "could not encode a table graphics module");
        ShaderProgramKey restored_key;
        uint32_t restored_cursor = 0;
        ShaderModule restored;
        std::vector<uint32_t> restored_spirv, restored_plain;
        const auto decode = [&](std::span<const uint8_t> data) {
            Reader reader {.bytes = data};
            Record kind {};
            IoAll(reader, kind);
            return kind == Record::TableModule &&
                   DecodeTableModuleRecord(reader, restored_key, restored_cursor, restored, restored_spirv, restored_plain);
        };
        Require(decode(bytes), "could not decode a table graphics module");
        Require(restored_key == key && restored_cursor == cursor && restored.id == module.id &&
                    restored.specialization == module.specialization,
                "the table module lookup identity changed");
        Require(restored.info.table_mode && restored.info.bindings == layout && restored.info.table_plan == table &&
                    restored.vertex_formats == module.vertex_formats && restored_spirv == spirv && restored_plain == plain_spirv,
                "the table module binding layout or program changed");
        Require(!decode(std::span(bytes).first(bytes.size() - 1)), "accepted a truncated table module");
        bytes.push_back(0x21u);
        Require(!decode(bytes), "accepted trailing bytes in a table module");
        Require(!EncodeTableModuleRecord(key, cursor + 1, module, spirv, plain_spirv, bytes),
                "accepted the wrong requested data cursor");
        module.specialization.samplers.front().indirect_root++;
        Require(!EncodeTableModuleRecord(key, cursor, module, spirv, plain_spirv, bytes),
                "accepted a table module with the wrong specialization for its ID");
    }
}

void NativeGraphicsRequiresExactTableStages() {
    ShaderModule vertex;
    vertex.id = 123u;
    vertex.info.stage = ShaderType::Vertex;
    vertex.info.table_mode = true;
    vertex.info.bindings.push_data_start_dword = PushData::MeshDrawDwordCount;
    ShaderModule pixel = vertex;
    pixel.id = 456u;
    pixel.info.stage = ShaderType::Pixel;
    pixel.info.bindings.push_data_start_dword = PushData::PixelStart;
    ShaderModule plain = pixel;
    plain.id ^= PlainModuleIdXor;
    GraphicsPipelineKey key {.stage_ids = {vertex.id, 0, 0, plain.id}};
    Require(ValidNativeGraphicsStages(key, {&vertex, nullptr, nullptr, &plain}),
            "native pipeline could not find the recorded plain pixel stage");
    Require(!ValidNativeGraphicsStages(key, {&vertex, nullptr, nullptr, &pixel}),
            "native pipeline accepted a different pixel variant");
    Require(!ValidNativeGraphicsStages(key, {&vertex, nullptr, nullptr, nullptr}),
            "native pipeline accepted a missing pixel stage");
    plain.info.table_mode = false;
    Require(!ValidNativeGraphicsStages(key, {&vertex, nullptr, nullptr, &plain}),
            "native pipeline accepted a standard graphics layout");
    key.stage_ids[3] = 0;
    Require(ValidNativeGraphicsStages(key, {&vertex, nullptr, nullptr, nullptr}),
            "native pipeline rejected a vertex-only variant");
    key.stage_ids[1] = vertex.id;
    Require(!ValidNativeGraphicsStages(key, {&vertex, &vertex, nullptr, nullptr}),
            "native pipeline accepted an unsupported stage layout");
}

void StoredComputeModuleSelection() {
    using namespace ShaderStoreFormat;

    const auto frame = [](ShaderType stage, uint64_t id, ShaderBvh bvh = ShaderBvh::None, uint32_t mode = 0, uint8_t paths = 0) {
        ShaderStoreFormat::Key key {.stage = stage, .hash = id};
        ShaderModule module;
        module.id = id;
        module.info.stage = stage;
        module.bvh = bvh;
        module.rt_mode = mode;
        module.bvh_paths = paths;
        module.info.bindings.format_count = 2;
        module.info.bindings.image_bank_count = 3;
        const std::vector<uint8_t> plan;
        const std::vector<uint32_t> spirv {0x07230203u, 0x00010300u, 0u, 1u, 0u};
        const std::vector<uint32_t> plain;
        Writer record;
        IoAll(record, Record::Module);
        IoStoreModule(record, key, module, plan, spirv, plain);
        return StoreFrame(record.bytes);
    };
    const std::array<uint8_t, 3> expected {1, 2, 3};
    const std::string header(reinterpret_cast<const char*>(expected.data()), expected.size());
    const auto compute = frame(ShaderType::Compute, 42);
    const auto pixel = frame(ShaderType::Pixel, 17);
    ShaderModule module;
    std::vector<uint32_t> spirv;
    std::string error;
    const auto load = [&](std::string contents, uint64_t id) {
        std::istringstream stream(std::move(contents));
        return LoadStoredComputeModule(stream, expected, id, module, spirv, error);
    };
    Require(load(header + pixel + compute, 42) && module.id == 42 && module.spirv_words == spirv.size() &&
                spirv.size() == 5 && spirv.front() == 0x07230203u,
            "replay did not select the requested compute record");
    Require(module.info.bindings.format_count == 2 && module.info.bindings.image_bank_count == 3,
            "replay lost the shader data layout of the stored compute module");
    Require(!load(header + compute, 43) && error.find("not found") != std::string::npos,
            "replay accepted a missing ID");
    Require(!load(header + pixel, 17) && error.find("not a compute") != std::string::npos,
            "replay accepted a graphics module");
    Require(!load(header + compute + compute, 42) && error.find("duplicate") != std::string::npos,
            "replay accepted duplicate IDs");
    const auto paths = static_cast<uint8_t>(BvhPath::Recorded) | static_cast<uint8_t>(BvhPath::Native) | static_cast<uint8_t>(BvhPath::Empty);
    Require(load(header + frame(ShaderType::Compute, 42, ShaderBvh::Bvh4, 2, paths), 42) && module.bvh_paths == paths,
            "stored compute module lost mixed BVH paths");
    const auto native = frame(ShaderType::Compute, 42, ShaderBvh::Bvh4, 2);
    const auto guest = frame(ShaderType::Compute, 42, ShaderBvh::Bvh4, 0);
    Require(load(header + native + guest, 42) && module.bvh == ShaderBvh::Bvh4 && module.rt_mode == 2 && module.bvh_paths == 0,
            "replay lost a shader shared by two traversal modes");
    Require(!load(header + native + guest + guest, 42) && error.find("duplicate") != std::string::npos,
            "replay accepted the same traversal mode twice");
    Require(!load("bad" + compute, 42) && error.find("incompatible") != std::string::npos,
            "replay accepted an incompatible header");
    Require(!load(header + compute + pixel.substr(0, pixel.size() - 1), 42),
            "replay accepted a truncated frame after the selected module");
}

void GenericShapeRefusalsNameTheirReason() {
    const auto refusal = [](const ResourcePlan& plan) -> std::string {
        ResourceSpecialization shape;
        const char* reason = nullptr;
        if (GenericGraphicsShape(plan, shape, &reason)) return "accepted";
        return reason == nullptr ? "unnamed" : reason;
    };
    const auto graphics = [] {
        ResourcePlan plan;
        plan.stage = ShaderType::Vertex;
        plan.resource_tracking_complete = true;
        plan.srt_plan_complete = true;
        return plan;
    };
    const auto table = [](bool array) {
        DescriptorSource source;
        source.dword_count = 8;
        source.indirect_descriptor.emplace();
        source.indirect_descriptor->table_array = array;
        return source;
    };

    auto loose = graphics();
    loose.descriptor_sources.push_back(table(false));
    Require(refusal(loose) == "indirect_descriptor_not_table_array", "a non-array indirect descriptor was not named");

    auto two = graphics();
    two.descriptor_sources.push_back(table(true));
    two.descriptor_sources.push_back(table(true));
    Require(refusal(two) == "several_indirect_tables", "two indirect tables were not named");

    auto written = graphics();
    written.stage = ShaderType::Pixel;
    auto& buffer = written.info.buffers.emplace_back();
    buffer.formatted = true;
    buffer.written = true;
    Require(refusal(written) == "formatted_buffer_written", "a written formatted buffer was not named");

    const auto direct_formatted = [&](bool written_buffer, bool atomic, bool typed) {
        auto plan = graphics();
        plan.stage = ShaderType::Pixel;
        plan.descriptor_sources.emplace_back().dword_count = 4;
        auto& resource = plan.info.buffers.emplace_back();
        resource.source = 0;
        resource.formatted = true;
        resource.read = true;
        resource.written = written_buffer;
        resource.atomic = atomic;
        plan.buffer_vector_access.assign(1, true);
        auto& memory = plan.memory_info.emplace_back();
        memory.kind = ResourceKind::Buffer;
        memory.resource = 0;
        memory.formatted = true;
        memory.typed = typed;
        memory.data_format = 4;
        memory.number_format = 1;
        return plan;
    };
    const auto live_shape = [](const ResourcePlan& plan, ResourceSpecialization& shape) {
        constexpr auto live = RuntimeBufferAddressing | RuntimeBufferFormat;
        return GenericGraphicsShape(plan, shape) && shape.buffers.size() == 1 &&
               (shape.buffers[0].packed_stride & live) == live;
    };
    ResourceSpecialization live;
    Require(live_shape(direct_formatted(true, false, false), live),
            "a direct formatted buffer written through its live format was refused");
    Require(live_shape(direct_formatted(false, false, false), live),
            "a direct formatted buffer read through its live format was refused");
    Require(refusal(direct_formatted(true, true, false)) == "formatted_buffer_atomic",
            "an atomic formatted buffer was not named");
    const auto typed_write = refusal(direct_formatted(true, false, true));
    Require(typed_write == "formatted_buffer_written",
            ("a typed formatted write without a live format was not named: " + typed_write).c_str());

    const auto bind = [&](bool typed, uint64_t base, uint32_t records, uint32_t format) {
        const auto plan = direct_formatted(false, false, typed);
        ResourceSpecialization shape;
        if (!GenericGraphicsShape(plan, shape)) return false;
        ResourceSnapshot snapshot;
        auto& value = snapshot.buffers.emplace_back();
        value.dword_count = 4;
        value.dwords[0] = static_cast<uint32_t>(base);
        value.dwords[1] = static_cast<uint32_t>(base >> 32u) | (2u << 16u);
        value.dwords[2] = records;
        value.dwords[3] = 0xfacu | (format << 12u) | (1u << 24u);
        return BindGenericGraphics(plan, snapshot, shape, shape);
    };
    Require(bind(false, 0x10002u, 4, 11), "a live 16-bit format two bytes into a word did not bind the generic form");
    Require(!bind(false, 0x10000u, 4, 0), "a populated buffer with an unknown live format bound the generic form");
    Require(bind(false, 0x10000u, 0, 0), "an empty buffer with an unknown live format did not bind the generic form");
    Require(!bind(true, 0x10002u, 4, 20), "a typed formatted buffer two bytes into a word bound the generic form");
    Require(bind(true, 0x10000u, 4, 20), "an aligned typed formatted buffer did not bind the generic form");

    auto compute = graphics();
    compute.stage = ShaderType::Compute;
    Require(refusal(compute) == "stage", "a compute stage was not named");

    auto single = graphics();
    single.descriptor_sources.push_back(table(true));
    Require(refusal(single) == "accepted", "a single table array was refused");

    const auto table_image = [&](bool compare, bool written) {
        auto plan = graphics();
        plan.stage = ShaderType::Pixel;
        plan.descriptor_sources.push_back(table(true));
        auto& image = plan.info.images.emplace_back();
        image.source = 0;
        image.resource_class = ImageResourceClass::Sampled;
        image.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
        image.depth_compare = compare;
        image.written = written;
        return plan;
    };
    Require(refusal(table_image(true, false)) == "accepted", "a compared table image was refused");
    Require(refusal(table_image(false, true)) == "table_image_not_plain_sampled",
            "a written table image was not named");

    const auto selected = [&] {
        auto source = table(false);
        source.indirect_descriptor->selector.emplace();
        source.indirect_descriptor->selector->source = 1;
        return source;
    };
    auto chosen = table_image(false, false);
    chosen.descriptor_sources.push_back(selected());
    auto& chosen_image = chosen.info.images.emplace_back(chosen.info.images.front());
    chosen_image.source = 1;
    Require(refusal(chosen) == "accepted", "a table with an image chosen by a selector was refused");

    auto chosen_buffer = graphics();
    chosen_buffer.descriptor_sources.push_back(selected());
    chosen_buffer.info.buffers.emplace_back().source = 0;
    Require(refusal(chosen_buffer) == "indirect_descriptor_not_table_array",
            "a buffer chosen by a selector was not named");
}

void GenericSelectedCandidates() {
    ResourcePlan plan;
    plan.stage = ShaderType::Pixel;
    plan.resource_tracking_complete = true;
    plan.srt_plan_complete = true;
    plan.srt_reads.resize(5);
    plan.descriptor_sources.resize(3);
    for (const uint32_t chosen: {1u, 2u}) {
        plan.descriptor_sources[chosen].dword_count = chosen == 1u ? 8u : 4u;
        auto& indirect = plan.descriptor_sources[chosen].indirect_descriptor.emplace();
        indirect.selector.emplace();
        indirect.selector->source = 0;
    }
    for (const uint32_t source: {0u, 1u}) {
        auto& image = plan.info.images.emplace_back();
        image.source = source;
        image.resource_class = ImageResourceClass::Sampled;
        image.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
    }
    plan.info.samplers.emplace_back().source = 2;
    ResourceSpecialization shape;
    Require(GenericGraphicsShape(plan, shape), "images and samplers chosen by a selector were refused");
    Require(shape.images.size() == 7 && shape.samplers.size() == 16, "wrong count of selected candidates");
    Require(shape.images[1].indirect_root == 1 && shape.images[1].indirect_mapping_offset == 5 &&
                shape.images[1].indirect_search_iterations == 4,
            "the selected image does not search a mapping placed after the walked table");
    for (uint32_t child = 2; child < 5; ++child) {
        Require(shape.images[child].indirect_root == 1 && shape.images[child].indirect_search_iterations == 0 &&
                    shape.images[child].numeric_class == Prospero::TextureNumericClass::Float,
                "a selected image candidate has the wrong shape");
    }
    Require(shape.images[0].indirect_root == 0 && shape.images[5].indirect_root == 0 &&
                shape.images[6].indirect_root == 0,
            "the direct image lost its typed banks after the selected candidates");
    Require(shape.samplers[0].indirect_root == 0 && shape.samplers[0].indirect_mapping_offset == 5 + 17 &&
                shape.samplers[0].indirect_search_iterations == 9,
            "the selected sampler does not search the mapping after the image mapping");

    const auto live_of = [&] {
        ResourceSpecialization live;
        live.images.assign(shape.images.begin(), shape.images.begin() + 5);
        live.images[0].indirect_root = ImageResource::NoIndirectImage;
        live.samplers = shape.samplers;
        return live;
    };
    const auto snapshot_of = [](size_t images, size_t samplers) {
        ResourceSnapshot snapshot;
        snapshot.images.resize(images, {.dword_count = 8});
        for (size_t i = 0; i < images; ++i) snapshot.images[i].dwords[0] = static_cast<uint32_t>(i + 1u);
        snapshot.samplers.resize(samplers, {.dword_count = 4});
        return snapshot;
    };
    auto snapshot = snapshot_of(5, 16);
    Require(BindGenericGraphics(plan, snapshot, live_of(), shape), "fixed selected candidates were refused");
    Require(snapshot.images.size() == shape.images.size() && snapshot.images[1].dwords[0] == 2 &&
                snapshot.images[4].dwords[0] == 5 && snapshot.images[0].dwords[0] == 1,
            "selected candidates moved during the generic binding");

    auto moved = live_of();
    moved.images[1].indirect_mapping_offset = 6;
    snapshot = snapshot_of(5, 16);
    Require(!BindGenericGraphics(plan, snapshot, moved, shape), "a mapping at another offset was bound");

    auto fewer = live_of();
    fewer.images.pop_back();
    snapshot = snapshot_of(4, 16);
    Require(!BindGenericGraphics(plan, snapshot, fewer, shape), "a missing candidate was bound");

    auto typed = live_of();
    typed.images[3].numeric_class = Prospero::TextureNumericClass::Uint;
    snapshot = snapshot_of(5, 16);
    Require(!BindGenericGraphics(plan, snapshot, typed, shape), "an integer candidate was bound as float");

    auto sampler_moved = live_of();
    sampler_moved.samplers[0].indirect_mapping_offset = 5;
    snapshot = snapshot_of(5, 16);
    Require(!BindGenericGraphics(plan, snapshot, sampler_moved, shape), "a sampler mapping at another offset was bound");
}

void GenericScalarTableHeap() {
    using ShaderRecompiler::Decoder::ImageDimension;
    const auto plan_of = [](ImageDimension dimension) {
        ResourcePlan plan;
        plan.stage = ShaderType::Pixel;
        plan.resource_tracking_complete = true;
        plan.srt_plan_complete = true;
        plan.srt_reads.resize(4);
        plan.descriptor_sources.resize(3);
        plan.descriptor_sources[0].dword_count = 4;
        plan.descriptor_sources[1].dword_count = 8;
        auto& indirect = plan.descriptor_sources[1].indirect_descriptor.emplace();
        indirect.table_scalar = true;
        indirect.table_source = 0;
        plan.descriptor_sources[2].dword_count = 8;
        for (const uint32_t source: {1u, 2u}) {
            auto& image = plan.info.images.emplace_back();
            image.source = source;
            image.resource_class = ImageResourceClass::Sampled;
            image.dimension = source == 1u ? dimension : ImageDimension::Dim2D;
        }
        return plan;
    };
    auto plan = plan_of(ImageDimension::Dim2DArray);
    ResourceSpecialization shape;
    const char* reason = nullptr;
    Require(GenericGraphicsShape(plan, shape, &reason), "an image of a bounded scalar table was refused");
    Require(shape.images.size() == 11,
            "a scalar table image does not get one heap view per fixed kind, nor the direct image three");
    Require(shape.images[0].heap && shape.images[0].indirect_root == 0 && shape.images[0].indirect_mapping_offset == 4 &&
                shape.images[0].indirect_search_iterations == 0 && !shape.images[0].cube &&
                shape.images[0].numeric_class == Prospero::TextureNumericClass::Float,
            "the heap root does not read its slots right after the walked table");
    const std::array<std::pair<Prospero::TextureNumericClass, bool>, 6> kinds {{
        {Prospero::TextureNumericClass::Float, false}, {Prospero::TextureNumericClass::Float, true},
        {Prospero::TextureNumericClass::Uint, false},  {Prospero::TextureNumericClass::Uint, true},
        {Prospero::TextureNumericClass::Sint, false},  {Prospero::TextureNumericClass::Sint, true}}};
    for (uint32_t kind = 0; kind < kinds.size(); ++kind) {
        const auto& child = shape.images[2 + kind];
        Require(child.heap && child.indirect_root == 0 && child.indirect_mapping_offset == 4 &&
                    child.numeric_class == kinds[kind].first && child.cube == kinds[kind].second,
                "a heap view is not the fixed kind of its arm");
    }
    Require(shape.images[1].heap && shape.images[1].indirect_root == 1 && shape.images[1].indirect_mapping_offset == 7 &&
                shape.images[1].numeric_class == Prospero::TextureNumericClass::Float && !shape.images[1].cube,
            "the direct image does not read its own heap words after those of the table");
    const std::array<Prospero::TextureNumericClass, 3> direct_kinds {
        Prospero::TextureNumericClass::Float, Prospero::TextureNumericClass::Uint, Prospero::TextureNumericClass::Sint};
    for (uint32_t kind = 0; kind < direct_kinds.size(); ++kind) {
        const auto& child = shape.images[8 + kind];
        Require(child.heap && child.indirect_root == 1 && child.indirect_mapping_offset == 7 &&
                    child.numeric_class == direct_kinds[kind] && !child.cube,
                "a heap view of the direct image is not the fixed kind of its arm");
    }

    ResourceSpecialization flat;
    Require(GenericGraphicsShape(plan_of(ImageDimension::Dim2D), flat) && flat.images.size() == 8,
            "a 2D scalar table image and a direct image do not get three heap views each");
    auto compared = plan_of(ImageDimension::Dim2DArray);
    compared.info.images[0].depth_compare = true;
    ResourceSpecialization depth;
    Require(GenericGraphicsShape(compared, depth) && depth.images.size() == 7 &&
                depth.images[2].numeric_class == Prospero::TextureNumericClass::Float &&
                depth.images[3].numeric_class == Prospero::TextureNumericClass::Float,
            "a compared scalar table image is not limited to float views");

    const auto refused = [](const ResourcePlan& candidate) {
        ResourceSpecialization ignored;
        const char* why = nullptr;
        return !GenericGraphicsShape(candidate, ignored, &why) && std::string(why) == "indirect_descriptor_not_table_array";
    };
    auto written = plan_of(ImageDimension::Dim2DArray);
    written.info.images[0].written = true;
    Require(refused(written), "a written scalar table image was accepted");
    auto sampled = plan_of(ImageDimension::Dim2DArray);
    sampled.info.samplers.emplace_back().source = 1;
    Require(refused(sampled), "a sampler from a scalar table was accepted");
    auto wide = plan_of(ImageDimension::Dim2DArray);
    wide.info.images[0].r128 = true;
    Require(refused(wide), "a 128-bit scalar table image was accepted");
    auto pointers = plan_of(ImageDimension::Dim2DArray);
    pointers.descriptor_sources[1].indirect_descriptor->pointer_table.emplace();
    Require(refused(pointers), "a scalar table of pointers was accepted");
    auto unbounded = plan_of(ImageDimension::Dim2DArray);
    unbounded.descriptor_sources[1].indirect_descriptor->table_source = 7;
    Require(refused(unbounded), "an unbounded scalar table was accepted");

    const auto live_of = [&] {
        ResourceSpecialization live;
        live.images = shape.images;
        return live;
    };
    const auto snapshot_of = [](size_t images) {
        ResourceSnapshot snapshot;
        snapshot.images.resize(images, {.dword_count = 8});
        snapshot.images[1].dwords[0] = 7;
        return snapshot;
    };
    auto snapshot = snapshot_of(11);
    Require(BindGenericGraphics(plan, snapshot, live_of(), shape), "fixed heap views were refused");
    Require(snapshot.images.size() == shape.images.size() && snapshot.images[1].dwords[0] == 7,
            "the direct image moved during the generic binding of heap views");

    auto moved = live_of();
    for (uint32_t i: {0u, 2u, 3u, 4u, 5u, 6u, 7u}) moved.images[i].indirect_mapping_offset = 5;
    snapshot = snapshot_of(11);
    Require(!BindGenericGraphics(plan, snapshot, moved, shape), "heap slots at another offset were bound");

    auto swapped = live_of();
    std::swap(swapped.images[2], swapped.images[4]);
    snapshot = snapshot_of(11);
    Require(!BindGenericGraphics(plan, snapshot, swapped, shape), "heap views in another kind order were bound");

    auto fewer = live_of();
    fewer.images.pop_back();
    snapshot = snapshot_of(10);
    Require(!BindGenericGraphics(plan, snapshot, fewer, shape), "a missing heap view was bound");
}

void GenericImageTablesThroughHeap() {
    using ShaderRecompiler::Decoder::ImageDimension;
    struct Root {
        ImageDimension dimension;
        bool           cube;
        bool           compare = false;
        bool           skip    = false;
    };
    const auto plan_of = [](std::initializer_list<Root> roots) {
        ResourcePlan plan;
        plan.stage = ShaderType::Pixel;
        plan.resource_tracking_complete = true;
        plan.srt_plan_complete = true;
        plan.srt_reads.resize(4);
        plan.descriptor_sources.resize(3);
        plan.descriptor_sources[0].dword_count = 4;
        plan.descriptor_sources[1].dword_count = 8;
        auto& indirect = plan.descriptor_sources[1].indirect_descriptor.emplace();
        indirect.table_array = true;
        indirect.table_source = 0;
        indirect.table_mask = 0x7ffffffu << 5u;
        plan.descriptor_sources[2].dword_count = 8;
        for (const auto& root: roots) {
            auto& image = plan.info.images.emplace_back();
            image.source = 1;
            image.resource_class = ImageResourceClass::Sampled;
            image.dimension = root.dimension;
            image.cube = root.cube;
            image.depth_compare = root.compare;
            image.skip_degamma = root.skip;
        }
        auto& direct = plan.info.images.emplace_back();
        direct.source = 2;
        direct.resource_class = ImageResourceClass::Sampled;
        direct.dimension = ImageDimension::Dim2D;
        return plan;
    };
    const auto table_form = [](const ResourcePlan& plan, const ResourceSpecialization& shape) {
        const auto roots = plan.info.images.size() - 1u;
        if (shape.images.size() != plan.info.images.size() + roots + 3u) return false;
        for (uint32_t i = 0; i < roots; ++i) {
            const auto& root  = shape.images[i];
            const auto& child = shape.images[plan.info.images.size() + i];
            const auto  offset = 4u + 3u * i;
            if (!root.heap || root.indirect_root != i || root.indirect_mapping_offset != offset || root.table_capacity != 0u ||
                root.table != ImageResource::NoImageTable || root.cube || root.indirect_search_iterations != 0u ||
                !child.heap || child.indirect_root != i || child.indirect_mapping_offset != offset ||
                child.table_capacity != 0u || child.numeric_class != Prospero::TextureNumericClass::Float ||
                child.cube != plan.info.images[i].cube || child.skip_degamma)
                return false;
        }
        const auto direct = static_cast<uint32_t>(roots);
        const auto offset = 4u + 3u * direct;
        const auto& view  = shape.images[direct];
        if (!view.heap || view.indirect_root != direct || view.indirect_mapping_offset != offset || view.table_capacity != 0u)
            return false;
        const std::array<Prospero::TextureNumericClass, 3> kinds {
            Prospero::TextureNumericClass::Float, Prospero::TextureNumericClass::Uint, Prospero::TextureNumericClass::Sint};
        for (uint32_t kind = 0; kind < kinds.size(); ++kind) {
            const auto& child = shape.images[2 * roots + 1 + kind];
            if (!child.heap || child.indirect_root != direct || child.indirect_mapping_offset != offset ||
                child.numeric_class != kinds[kind] || child.cube)
                return false;
        }
        return true;
    };
    const auto plan = plan_of({{ImageDimension::Dim2DArray, false}, {ImageDimension::Dim2D, false},
                               {ImageDimension::Dim2D, false}, {ImageDimension::Dim2DArray, true}});
    ResourceSpecialization shape;
    const char* reason = nullptr;
    Require(GenericGraphicsShape(plan, shape, &reason), "a pixel stage with a table of images was refused");
    Require(table_form(plan, shape),
            "a table image does not read one fixed float heap view at a fixed offset, without a table capacity");
    ResourceSpecialization again;
    Require(GenericGraphicsShape(plan, again) && again == shape, "the generic form of a table depends on more than the program");

    const auto live_of = [&] {
        ResourceSpecialization live;
        live.images = shape.images;
        return live;
    };
    const auto snapshot_of = [](size_t images) {
        ResourceSnapshot snapshot;
        snapshot.images.resize(images, {.dword_count = 8});
        snapshot.images[4].dwords[0] = 9;
        return snapshot;
    };
    auto snapshot = snapshot_of(12);
    Require(BindGenericGraphics(plan, snapshot, live_of(), shape), "fixed table heap views were refused");
    Require(snapshot.images.size() == shape.images.size() && snapshot.images[4].dwords[0] == 9,
            "the direct image moved during the generic binding of table heap views");

    auto moved = live_of();
    for (uint32_t i: {1u, 6u}) moved.images[i].indirect_mapping_offset = 5;
    snapshot = snapshot_of(12);
    Require(!BindGenericGraphics(plan, snapshot, moved, shape), "table heap slots at another offset were bound");

    auto uint_view = live_of();
    uint_view.images[6].numeric_class = Prospero::TextureNumericClass::Uint;
    snapshot = snapshot_of(12);
    Require(!BindGenericGraphics(plan, snapshot, uint_view, shape), "a table read as integers was bound as float");

    auto flat_cube = live_of();
    flat_cube.images[8].cube = false;
    snapshot = snapshot_of(12);
    Require(!BindGenericGraphics(plan, snapshot, flat_cube, shape), "a cube table image was bound as a flat array");

    auto fewer = live_of();
    fewer.images.pop_back();
    snapshot = snapshot_of(11);
    Require(!BindGenericGraphics(plan, snapshot, fewer, shape), "a missing table heap view was bound");

    auto table_form_live = live_of();
    table_form_live.images[2].heap = false;
    table_form_live.images[2].table = 0;
    table_form_live.images[2].table_capacity = 65536;
    snapshot = snapshot_of(12);
    Require(!BindGenericGraphics(plan, snapshot, table_form_live, shape), "a table bound through a descriptor array was bound");

    const auto wide_plan = plan_of({{ImageDimension::Dim1D, false}, {ImageDimension::Dim1D, false, false, true},
                                    {ImageDimension::Dim2D, false}, {ImageDimension::Dim2D, false, false, true},
                                    {ImageDimension::Dim2DArray, true}, {ImageDimension::Dim3D, false},
                                    {ImageDimension::Dim3D, false, false, true}, {ImageDimension::Dim2D, false, true}});
    ResourceSpecialization wide;
    Require(GenericGraphicsShape(wide_plan, wide) && table_form(wide_plan, wide) &&
                wide.images[0].dimension == ImageDimension::Dim1D && wide.images[5].dimension == ImageDimension::Dim3D &&
                wide.images[9 + 5].dimension == ImageDimension::Dim3D && wide.images[9 + 4].cube,
            "1D, 2D, cube, 3D, compared and degamma table images do not each read one float heap view");
}

void SpeculationCoveredByRequestedLibraries() {
    ShaderModule vertex;
    ShaderModule pixel;
    vertex.id = 1;
    pixel.id = 2;
    vertex.info.stage = ShaderType::Vertex;
    pixel.info.stage = ShaderType::Pixel;
    const std::array<const ShaderModule*, 4> stages {&vertex, nullptr, nullptr, &pixel};
    HW::Context context;
    const HW::UserConfig user_config;
    GraphicsPipelineKey speculative {};
    speculative.stage_ids = {1, 0, 0, 2};
    speculative.static_params = LibraryStaticParameters(context, user_config, false, {}, true, false);

    auto drawn = speculative;
    drawn.rendering.color_count = 1;
    drawn.rendering.color_formats[0] = vk::Format::eR8G8B8A8Unorm;
    drawn.vertex_input.binding_count = 1;
    drawn.static_params.topology = vk::PrimitiveTopology::eTriangleList;
    drawn.static_params.color_mask[0] = 0xf;
    drawn.static_params.blend_enable[0] = true;
    auto other_targets = drawn;
    other_targets.rendering.color_formats[0] = vk::Format::eR16G16B16A16Sfloat;
    other_targets.static_params.blend_enable[0] = false;

    std::unordered_map<std::string, int> pre_rasterization;
    std::unordered_map<std::string, int> fragment_shader;
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, speculative, stages, nullptr),
            "a speculation was covered although no library of its state was requested");
    pre_rasterization.emplace(LibraryPartKey(PipelineLibraryPart::PreRasterization, drawn, stages, nullptr), 0);
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, speculative, stages, nullptr),
            "a speculation was covered by its pre-raster library alone");
    fragment_shader.emplace(LibraryPartKey(PipelineLibraryPart::FragmentShader, drawn, stages, nullptr), 0);
    Require(LibraryStateRequested(pre_rasterization, fragment_shader, speculative, stages, nullptr),
            "the libraries a draw requested do not cover the speculation of its shaders");
    Require(LibraryStateRequested(pre_rasterization, fragment_shader, other_targets, stages, nullptr),
            "the libraries of a draw do not serve a draw of the same shaders to other targets");
    auto culled = speculative;
    culled.static_params.polygon_mode = vk::PolygonMode::eLine;
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, culled, stages, nullptr),
            "libraries of another rasterization covered a speculation");
    auto sampled = speculative;
    sampled.static_params.samples = 4;
    Require(LibraryStateRequested(pre_rasterization, fragment_shader, sampled, stages, nullptr),
            "libraries of another sample count did not cover a speculation that does not shade each sample");
    auto shaded = sampled;
    shaded.static_params.sample_shading_enable = true;
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, shaded, stages, nullptr),
            "libraries without sample shading covered a speculation that shades each sample");
}


void RecordedGenericPipelinesServeNewOutputStates() {
    ShaderModule vertex;
    ShaderModule pixel;
    ShaderModule generic_vertex;
    ShaderModule generic_pixel;
    vertex.id = 1;
    pixel.id = 2;
    generic_vertex.id = 3;
    generic_pixel.id = 4;
    vertex.info.stage = generic_vertex.info.stage = ShaderType::Vertex;
    pixel.info.stage = generic_pixel.info.stage = ShaderType::Pixel;
    generic_vertex.info.bindings.generic_graphics = true;
    generic_pixel.info.bindings.generic_graphics = true;
    Require(RecordedLibrariesWanted({&vertex, nullptr, nullptr, &pixel}),
            "an exact recorded pipeline did not ask for its libraries");
    Require(RecordedLibrariesWanted({&generic_vertex, nullptr, nullptr, &generic_pixel}),
            "a generic recorded pipeline did not ask for its libraries");
    Require(RecordedLibrariesWanted({&generic_vertex, nullptr, nullptr, &pixel}) &&
                RecordedLibrariesWanted({&vertex, nullptr, nullptr, &generic_pixel}),
            "a mixed recorded pipeline did not ask for its libraries");
    Require(!RecordedLibrariesWanted({nullptr, nullptr, nullptr, &pixel}),
            "a recorded pipeline without a vertex stage asked for libraries it cannot link");
    Require(RecordedLibrariesWanted({&generic_vertex, nullptr, nullptr, nullptr}),
            "a generic recorded pipeline without a pixel stage did not ask for its pre-rasterization library");
    Require(!RecordedLibrariesWanted({&vertex, nullptr, nullptr, nullptr}),
            "an exact recorded pipeline without a pixel stage asked for libraries ahead");

    const std::array<const ShaderModule*, 4> stages {&generic_vertex, nullptr, nullptr, &pixel};
    HW::Context context;
    const HW::UserConfig user_config;
    GraphicsPipelineKey recorded {};
    recorded.stage_ids = {3, 0, 0, 2};
    recorded.static_params = LibraryStaticParameters(context, user_config, false, {}, true, false);
    recorded.rendering.color_count = 1;
    recorded.rendering.color_formats[0] = vk::Format::eR8G8B8A8Unorm;
    recorded.static_params.topology = vk::PrimitiveTopology::eTriangleList;
    recorded.static_params.color_mask[0] = 0xf;
    std::unordered_map<std::string, int> pre_rasterization;
    std::unordered_map<std::string, int> fragment_shader;
    pre_rasterization.emplace(LibraryPartKey(PipelineLibraryPart::PreRasterization, recorded, stages, nullptr), 0);
    fragment_shader.emplace(LibraryPartKey(PipelineLibraryPart::FragmentShader, recorded, stages, nullptr), 0);

    auto output = recorded;
    output.rendering.color_count = 2;
    output.rendering.color_formats[1] = vk::Format::eR16G16B16A16Sfloat;
    output.rendering.depth_format = vk::Format::eD32Sfloat;
    output.static_params.color_mask[0] = 0x7;
    output.static_params.blend_enable[0] = true;
    Require(LibraryStateRequested(pre_rasterization, fragment_shader, output, stages, nullptr),
            "the recorded libraries do not serve new targets and blending of the same shaders");
    auto input = recorded;
    input.static_params.topology = vk::PrimitiveTopology::eTriangleStrip;
    input.vertex_input.binding_count = 1;
    input.vertex_input.bindings[0] = {.stride = 32, .instance = 0};
    Require(LibraryStateRequested(pre_rasterization, fragment_shader, input, stages, nullptr),
            "the recorded libraries do not serve a new vertex input of the same shaders");
    auto clipped = recorded;
    clipped.static_params.depth_clip_enable = !clipped.static_params.depth_clip_enable;
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, clipped, stages, nullptr),
            "the recorded libraries served another rasterization");
    auto sampled = recorded;
    sampled.static_params.samples = 4;
    sampled.static_params.alpha_to_coverage_enable = true;
    Require(LibraryStateRequested(pre_rasterization, fragment_shader, sampled, stages, nullptr),
            "the recorded libraries did not serve another sample count and alpha to coverage without sample shading");
    auto shaded = sampled;
    shaded.static_params.sample_shading_enable = true;
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, shaded, stages, nullptr),
            "the recorded libraries served a draw that shades each sample");
    auto other_pixel = recorded;
    other_pixel.stage_ids[3] = 4;
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, other_pixel,
                                   {&generic_vertex, nullptr, nullptr, &generic_pixel}, nullptr),
            "the recorded libraries served another pixel shader");
}

void FragmentResourcesMoveToTheirOwnSet() {
    const auto module = [](uint32_t model) {
        return std::vector<uint32_t> {
            0x07230203u, 0x00010600u, 0u, 8u, 0u,
            (5u << 16u) | 15u, model, 1u, 0x6e69616du, 0u,
            (4u << 16u) | 71u, 2u, 34u, 0u,
            (4u << 16u) | 71u, 3u, 34u, 1u,
            (4u << 16u) | 71u, 2u, 33u, 0u,
        };
    };
    const auto fragment = module(4u);
    const auto moved = FragmentStageSpirv(fragment);
    Require(moved.size() == fragment.size(), "a fragment module was not rewritten");
    Require(moved[13] == FragmentDescriptorSet, "the fragment resources stayed in the pre-rasterization set");
    Require(moved[17] == 1u, "the image heap set of a fragment module moved");
    Require(moved[21] == 0u, "a binding number changed with the descriptor set");
    Require(FragmentStageSpirv(module(0u)).empty(), "a vertex module was rewritten");
    auto broken = fragment;
    broken[10] = 0u;
    Require(FragmentStageSpirv(broken).empty(), "a malformed module was rewritten");
}

void LibraryLayoutKeysFollowTheirOwnStage() {
    using Kind = ShaderRecompiler::IR::DescriptorBindingKind;
    using Part = PipelineLibraryPart;
    const auto stage = [](ShaderType type, uint32_t buffers) {
        ShaderModule module;
        module.info.stage = type;
        module.info.bindings.descriptor_mask |= uint64_t {1} << static_cast<uint32_t>(Kind::Buffers);
        module.info.bindings.descriptor_counts[static_cast<size_t>(Kind::Buffers)] = buffers;
        return module;
    };
    const auto vertex_a = stage(ShaderType::Vertex, 1);
    const auto vertex_b = stage(ShaderType::Vertex, 3);
    const auto pixel_a  = stage(ShaderType::Pixel, 2);
    const auto pixel_b  = stage(ShaderType::Pixel, 5);
    const auto key = [](const ShaderModule* vertex, const ShaderModule* pixel, Part part) {
        return GraphicsLibraryLayoutKey({vertex, nullptr, nullptr, pixel}, false, part);
    };
    Require(key(&vertex_a, &pixel_a, Part::FragmentShader) == key(&vertex_b, &pixel_a, Part::FragmentShader) &&
                key(nullptr, &pixel_a, Part::FragmentShader) == key(&vertex_a, &pixel_a, Part::FragmentShader),
            "the fragment shader library layout depends on the vertex stage");
    Require(key(&vertex_a, &pixel_a, Part::FragmentShader) != key(&vertex_a, &pixel_b, Part::FragmentShader),
            "two pixel stages with other bindings share a fragment shader library layout");
    Require(key(&vertex_a, &pixel_a, Part::PreRasterization) == key(&vertex_a, &pixel_b, Part::PreRasterization) &&
                key(&vertex_a, nullptr, Part::PreRasterization) == key(&vertex_a, &pixel_a, Part::PreRasterization),
            "the pre-rasterization library layout depends on the pixel stage");
    Require(key(&vertex_a, &pixel_a, Part::PreRasterization) != key(&vertex_b, &pixel_a, Part::PreRasterization),
            "two vertex stages with other bindings share a pre-rasterization library layout");
    Require(key(&vertex_a, &pixel_a, Part::PreRasterization) != key(&vertex_a, &pixel_a, Part::FragmentShader),
            "the two library parts share a layout key");
    auto vertex_rq              = vertex_a;
    vertex_rq.info.info.ray_query = true;
    auto pixel_rq               = pixel_a;
    pixel_rq.info.info.ray_query = true;
    Require(key(&vertex_rq, &pixel_a, Part::PreRasterization) != key(&vertex_a, &pixel_a, Part::PreRasterization) &&
                key(&vertex_rq, &pixel_a, Part::FragmentShader) == key(&vertex_a, &pixel_a, Part::FragmentShader),
            "a ray-query vertex stage did not isolate its pre-rasterization library layout key");
    Require(key(&vertex_a, &pixel_rq, Part::FragmentShader) != key(&vertex_a, &pixel_a, Part::FragmentShader) &&
                key(&vertex_a, &pixel_rq, Part::PreRasterization) == key(&vertex_a, &pixel_a, Part::PreRasterization),
            "a ray-query pixel stage did not isolate its fragment library layout key");
}

}

void StageLibraryStatesFollowTheRecordedPipelines() {
    const auto recorded = [](bool clip, vk::PolygonMode polygon, uint32_t samples, bool coverage,
                             bool shading = false) {
        GraphicsPipelineKey key {};
        key.static_params.depth_clip_enable        = clip;
        key.static_params.polygon_mode             = polygon;
        key.static_params.samples                  = samples;
        key.static_params.alpha_to_coverage_enable = coverage;
        key.static_params.sample_shading_enable    = shading;
        return key;
    };
    std::vector<GraphicsPipelineKey> keys;
    for (int i = 0; i < 700; i++) keys.push_back(recorded(true, vk::PolygonMode::eFill, 1, false));
    for (int i = 0; i < 200; i++) keys.push_back(recorded(false, vk::PolygonMode::eFill, 1, false));
    for (int i = 0; i < 80; i++) keys.push_back(recorded(true, vk::PolygonMode::eLine, 4, true, true));
    for (int i = 0; i < 60; i++) keys.push_back(recorded(true, vk::PolygonMode::eFill, 4, true));
    keys.push_back(recorded(false, vk::PolygonMode::eLine, 1, true));
    keys.push_back(recorded(true, vk::PolygonMode::ePoint, 1, false));
    const auto states = ChooseStageLibraryStates(keys);
    Require(states.pre_rasterization.size() == 3, "the rasterization states over the share were not all kept");
    Require(states.pre_rasterization[0].static_params.depth_clip_enable &&
                states.pre_rasterization[0].static_params.polygon_mode == vk::PolygonMode::eFill,
            "the most recorded rasterization state is not first");
    Require(!states.pre_rasterization[1].static_params.depth_clip_enable,
            "the second rasterization state is not the second most recorded");
    Require(states.pre_rasterization[2].static_params.polygon_mode == vk::PolygonMode::eLine,
            "the third rasterization state is not the third most recorded");
    Require(states.fragment.size() == 2, "the fragment states over the share were not kept");
    Require(states.fragment[0].static_params.samples == 1 && !states.fragment[0].static_params.alpha_to_coverage_enable,
            "the most recorded fragment state is not first");
    const auto& second = states.fragment[1].static_params;
    Require(second.samples == 4 && second.alpha_to_coverage_enable && second.sample_shading_enable,
            "the second fragment state is not the second most recorded one that changes the fragment shader library");
    const auto rare = ChooseStageLibraryStates(std::vector<GraphicsPipelineKey>(
        {recorded(true, vk::PolygonMode::eFill, 1, false), recorded(true, vk::PolygonMode::eFill, 1, false)}));
    Require(rare.pre_rasterization.size() == 1 && rare.fragment.size() == 1, "a single recorded state was not kept alone");
    std::vector<GraphicsPipelineKey> spread(200, recorded(true, vk::PolygonMode::eFill, 1, false));
    spread.push_back(recorded(false, vk::PolygonMode::eFill, 2, false));
    const auto thin = ChooseStageLibraryStates(spread);
    Require(thin.pre_rasterization.size() == 1 && thin.fragment.size() == 1, "a state under the share was kept");
    const auto none = ChooseStageLibraryStates({});
    Require(none.pre_rasterization.size() == 1 && none.fragment.size() == 1 &&
                none.pre_rasterization[0].static_params.depth_clip_enable && none.fragment[0].static_params.samples == 1,
            "without recorded pipelines the default state is not prepared");
}

void GraphicsCompilesAfterTheFirstDrawAreDefects() {
    using namespace std::chrono_literals;
    using GraphicsDefects::Kind;
    Require(!GraphicsDefects::Drawing() && GraphicsDefects::Total() == 0, "graphics defects were counted before any draw");
    GraphicsDefects::Note(Kind::FragmentShader, "recorded", 1600ms, 1);
    Require(GraphicsDefects::Total() == 0, "a library compiled at startup was counted as a defect");
    GraphicsDefects::NoteDrawing();
    GraphicsDefects::Note(Kind::FragmentShader, "link", 1500ms, 1);
    GraphicsDefects::Note(Kind::PreRasterization, "ahead", 800ms, 2);
    GraphicsDefects::Note(Kind::Whole, "whole-no-pixel", 2000ms, 3);
    Require(GraphicsDefects::Count(Kind::FragmentShader) == 1 && GraphicsDefects::Count(Kind::PreRasterization) == 1 &&
                GraphicsDefects::Count(Kind::Whole) == 1 && GraphicsDefects::Total() == 3,
            "graphics compiles after the first draw are not each counted as a defect of their kind");
    Require(GraphicsDefects::Summary() ==
                "graphics compiles after the first draw: 3 pr 1 (800.0 ms) fs 1 (1500.0 ms) whole 1 (2000.0 ms)",
            "the defect summary does not report each kind with its driver time");
    static std::vector<std::pair<std::uint32_t, std::uint64_t>> reported;
    GraphicsDefects::SetReport([](std::uint32_t kind, std::uint64_t shader) noexcept { reported.emplace_back(kind, shader); });
    GraphicsDefects::NoteTranslation(true, 400ms, 4, 0x41, 0x42);
    GraphicsDefects::NoteTranslation(false, 100ms, 5, 0x51, 0);
    const std::array<std::uint64_t, 4> plain_pixel {0x61, 0, 0, 0x42};
    GraphicsDefects::Note(Kind::FragmentShader, "link", 300ms, 4, plain_pixel);
    const std::array<std::uint64_t, 4> whole {0x51, 0, 0, 0x71};
    GraphicsDefects::Note(Kind::Whole, "whole", 200ms, 5, whole);
    GraphicsDefects::Note(Kind::FragmentShader, "link", 50ms, 4, plain_pixel);
    GraphicsDefects::SetReport(nullptr);
    Require(GraphicsDefects::Count(Kind::FragmentShader) == 3 && GraphicsDefects::Count(Kind::PreRasterization) == 2 &&
                GraphicsDefects::Count(Kind::Whole) == 1 && GraphicsDefects::Total() == 6,
            "a translated stage and the first library or pipeline its draw builds must count as one defect");
    Require(reported == std::vector<std::pair<std::uint32_t, std::uint64_t>> {{1, 4}, {0, 5}, {1, 4}},
            "each counted graphics defect must reach the run report with its kind and shader");
    Require(GraphicsDefects::Summary() ==
                "graphics compiles after the first draw: 6 pr 2 (900.0 ms) fs 3 (2250.0 ms) whole 1 (2200.0 ms)",
            "the compile time after a translation must add to its kind without counting again");
}

void StoreCodecRoundTrips() {
    uint64_t stamp = 0;
    const std::array<uint8_t, 8> stamp_bytes {0x11u, 0x22u, 0x33u, 0x44u, 0x55u, 0x66u, 0x77u, 0x88u};
    Require(ReadStoreHeaderStamp(stamp_bytes, stamp) && stamp == 0x8877665544332211ull,
            "ReadStoreHeaderStamp did not decode the header stamp");
    Require(!ReadStoreHeaderStamp(std::span(stamp_bytes).first(7), stamp),
            "ReadStoreHeaderStamp accepted a truncated header");

    uint64_t                         header_stamp = 0x123456789abcdef0ull;
    uint32_t                         header_limit = 65536u;
    uint32_t                         header_sg = 32u;
    uint32_t                         header_csg = 64u;
    Writer                           stored_header_writer;
    ShaderRecompiler::Spirv::Profile stored_profile {};
    ShaderStoreFormat::IoStoreHeader(stored_header_writer, header_stamp, stored_profile, header_limit, header_sg,
                                     header_csg);
    Writer                           expected_header_writer;
    ShaderRecompiler::Spirv::Profile expected_profile {};
    expected_profile.ray_query     = true;
    expected_profile.float_min_max = ShaderRecompiler::Spirv::FloatMinMax::Exact;
    ShaderStoreFormat::IoStoreHeader(expected_header_writer, header_stamp, expected_profile, header_limit, header_sg,
                                     header_csg);
    std::string header_diff;
    Require(FormatStoreHeaderDiff(stored_header_writer.bytes, expected_header_writer.bytes, header_diff) &&
                header_diff.find("ray_query (false -> true)") != std::string::npos &&
                header_diff.find("float_min_max (0 -> 2)") != std::string::npos,
            "FormatStoreHeaderDiff did not report expected differences");

    const std::vector<uint32_t> spirv {0x07230203u, 0x00010300u, 0u, 1u, 0u};
    const std::vector<uint32_t> plain {0x07230203u, 0x00010300u, 0u, 2u, 0u};

    ResourcePlan plan;
    Fill(plan, Value(5u));
    ShaderModule mod;
    mod.id = 0x101u;
    mod.info.stage = ShaderType::Pixel;
    mod.info.shader_hash = 0x998877u;
    std::vector<uint8_t> mod_record;
    Require(EncodeModuleRecord(ShaderType::Pixel, 0x998877u, 3u, {10u, 20u}, plan, mod, spirv, plain, mod_record),
            "could not encode module record for StoreCodecRoundTrips");

    std::vector<uint8_t> mod_raw_plan;
    DecodedStoreRecord   mod_raw;
    Require(DecodeStoreRawRecord(mod_record, mod_raw, &mod_raw_plan, false) &&
                mod_raw.kind == StoreRecordKind::Module && !mod_raw_plan.empty() && !mod_raw.plan_loaded &&
                mod_raw.spirv == spirv && mod_raw.plain_spirv == plain,
            "DecodeStoreRawRecord did not decode module payload");

    std::vector<uint8_t> meta_bytes;
    Require(EncodeStoreModuleMeta(mod_raw.key, mod, mod_raw_plan, meta_bytes),
            "EncodeStoreModuleMeta failed");
    ShaderProgramKey meta_key;
    ShaderModule     meta_mod;
    ResourcePlan     meta_plan;
    bool             meta_plan_loaded = false;
    Require(DecodeStoreModuleMeta(meta_bytes, true, meta_key, meta_mod, meta_plan, meta_plan_loaded) &&
                meta_plan_loaded && meta_key == mod_raw.key && meta_mod.id == mod.id,
            "DecodeStoreModuleMeta round-trip mismatch");

    const ShaderProgramKey tbl_key {ShaderType::Vertex, 0x445566u, 2u, {7u, TableShaderKeyMarker}};
    const auto cursor = PushData::GraphicsStageCursor(ShaderType::Vertex);
    ShaderModule tbl_mod;
    tbl_mod.info.stage = ShaderType::Vertex;
    tbl_mod.info.shader_hash = tbl_key.hash;
    tbl_mod.info.table_mode = true;
    tbl_mod.info.bindings.table_block_dwords = 2;
    tbl_mod.info.bindings.push_data_start_dword =
        PushData::StartFor(cursor, tbl_mod.info.bindings.ShaderDataDwords());
    Writer tbl_identity;
    IoAll(tbl_identity, tbl_key.stage, tbl_key.hash, tbl_key.user_data_count, tbl_key.static_state,
          tbl_mod.info.bindings.push_data_start_dword, tbl_mod.specialization);
    tbl_mod.id = XXH3_64bits(tbl_identity.bytes.data(), tbl_identity.bytes.size());
    std::vector<uint8_t> tbl_record;
    Require(EncodeTableModuleRecord(tbl_key, cursor, tbl_mod, spirv, {}, tbl_record),
            "could not encode table module record for StoreCodecRoundTrips");

    GraphicsPipelineKey gfx_key {};
    gfx_key.stage_ids = {1u, 0u, 0u, 2u};
    gfx_key.static_params.polygon_mode = vk::PolygonMode::eLine;
    std::vector<uint8_t> gfx_record;
    Require(EncodePipelineRecord(gfx_key, false, gfx_record), "could not encode graphics pipeline record");

    GraphicsPipelineKey native_key {};
    native_key.stage_ids = {11u, 0u, 0u, 22u};
    native_key.static_params.samples = 4u;
    std::vector<uint8_t> native_record;
    Require(EncodePipelineRecord(native_key, true, native_record),
            "could not encode native graphics pipeline record");

    ShaderTessellationInputInfo tess_layout {};
    tess_layout.input_control_points = 3u;
    tess_layout.output_control_points = 4u;
    tess_layout.ls_stride = 16u;
    tess_layout.hs_stride = 12u;
    tess_layout.merged_hull = 1u;
    std::vector<uint8_t> tess_record;
    Require(EncodeLayoutRecord(0xabcdu, tess_layout, tess_record), "could not encode tessellation layout record");

    std::vector<uint8_t> stream;
    for (const auto& rec : {mod_record, tbl_record, gfx_record, native_record, tess_record}) {
        std::vector<uint8_t> framed;
        uint64_t             checksum = 0;
        Require(EncodeStoreFrame(rec, framed, &checksum) && checksum != 0, "EncodeStoreFrame failed");
        stream.insert(stream.end(), framed.begin(), framed.end());
    }

    std::vector<DecodedStoreRecord> decoded_records;
    std::span<const uint8_t> rest = stream;
    while (!rest.empty()) {
        std::span<const uint8_t> frame;
        uint64_t                 next_checksum = 0;
        Require(NextStoreFrame(rest, frame, &next_checksum), "NextStoreFrame failed on valid stream");
        DecodedStoreRecord decoded;
        Require(DecodeStoreRecord(frame, decoded) && decoded.checksum == next_checksum,
                "DecodeStoreRecord failed on valid frame");
        decoded_records.push_back(std::move(decoded));
        rest = rest.subspan(frame.size());
    }
    Require(decoded_records.size() == 5, "unexpected record count decoded from stream");
    Require(decoded_records[0].kind == StoreRecordKind::Module && decoded_records[0].plan_loaded &&
                decoded_records[0].module.id == mod.id && decoded_records[0].spirv == spirv &&
                decoded_records[0].plain_spirv == plain,
            "module record round-trip mismatch");
    Require(decoded_records[1].kind == StoreRecordKind::TableModule && decoded_records[1].table_cursor == cursor &&
                decoded_records[1].key == tbl_key && decoded_records[1].spirv == spirv,
            "table module record round-trip mismatch");
    Require(decoded_records[2].kind == StoreRecordKind::GraphicsPipeline &&
                decoded_records[2].pipeline == gfx_key,
            "graphics pipeline record round-trip mismatch");
    Require(decoded_records[3].kind == StoreRecordKind::NativeGraphicsPipeline &&
                decoded_records[3].pipeline == native_key,
            "native graphics pipeline record round-trip mismatch");
    Require(decoded_records[4].kind == StoreRecordKind::TessellationLayout &&
                decoded_records[4].layout_key == 0xabcdu &&
                decoded_records[4].layout.input_control_points == tess_layout.input_control_points &&
                decoded_records[4].layout.output_control_points == tess_layout.output_control_points &&
                decoded_records[4].layout.ls_stride == tess_layout.ls_stride &&
                decoded_records[4].layout.hs_stride == tess_layout.hs_stride &&
                decoded_records[4].layout.merged_hull == tess_layout.merged_hull,
            "tessellation layout record round-trip mismatch");

    std::span<const uint8_t> first_frame;
    Require(NextStoreFrame(stream, first_frame), "could not slice first frame");
    std::vector<uint8_t> corrupted(first_frame.begin(), first_frame.end());
    corrupted.back() ^= 0x5au;
    DecodedStoreRecord bad_record;
    Require(!DecodeStoreRecord(corrupted, bad_record), "DecodeStoreRecord accepted corrupted payload");
    Require(!DecodeStoreRecord(std::span(first_frame).first(first_frame.size() - 1), bad_record),
            "DecodeStoreRecord accepted truncated frame");
    std::span<const uint8_t> truncated_out;
    Require(!NextStoreFrame(std::span(first_frame).first(first_frame.size() - 1), truncated_out),
            "NextStoreFrame accepted truncated frame");
}

int main() {
    StageLibraryStatesFollowTheRecordedPipelines();
    FragmentResourcesMoveToTheirOwnSet();
    LibraryLayoutKeysFollowTheirOwnStage();
    HealthyPlanRoundTrips();
    ImpossibleOperandRefusesThePlan();
    ImpossibleValueOutsideInstructionsRefusesThePlan();
    InstructionOutsideThePlanRefusesThePlan();
    RefusedPlanAbandonsTheStoreEntry();
    GraphicsStageDataRoundTrips();
    StoredShaderDataLayoutRoundTrips();
    GenericStageDataRoundTrips();
    GenericSampledImageBanks();
    GenericShapeRefusalsNameTheirReason();
    GenericSelectedCandidates();
    GenericScalarTableHeap();
    GenericImageTablesThroughHeap();
    SpeculationCoveredByRequestedLibraries();
    RecordedGenericPipelinesServeNewOutputStates();
    TableGraphicsModuleRoundTrips();
    NativeGraphicsRequiresExactTableStages();
    StoredComputeModuleSelection();
    LinkedComputeStoreServesStoredLayout();
    GraphicsCompilesAfterTheFirstDrawAreDefects();
    StoreCodecRoundTrips();
    std::puts("kyty_shim_shader_store_encode: ok");
    return 0;
}
