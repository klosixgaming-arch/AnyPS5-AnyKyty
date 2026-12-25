#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <regex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr std::uint64_t GuestBase = 0x200800000;
constexpr std::uint64_t Block = 0x10000;
constexpr std::uint64_t VertexHeader = GuestBase + 0x100;
constexpr std::uint64_t PixelHeader = GuestBase + 0x300;
constexpr std::uint64_t VertexCode = GuestBase + 0x800;
constexpr std::uint64_t PixelCode = GuestBase + 0x900;
constexpr std::uint64_t Commands = GuestBase + 0x1000;
constexpr std::uint64_t Depth = GuestBase + Block;
constexpr std::uint64_t Color = GuestBase + 6 * Block;
constexpr std::uint64_t Records = GuestBase + 12 * Block;
constexpr std::uint64_t Textures = GuestBase + 13 * Block;
constexpr std::uint64_t SamplerTable = Textures + 0x4000;
constexpr std::uint64_t Indices = Textures + 0x8000;
constexpr std::uint64_t GuestBytes = 14 * Block;
constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 4;
constexpr std::uint32_t RecordBytes = 16;
constexpr std::uint32_t RecordCount = 4;
constexpr std::uint32_t Format32UInt = 20;
constexpr std::uint32_t Format8888 = 56;
constexpr std::uint32_t TextureTexels = 16;
constexpr std::uint32_t SwizzleXyzw = 0xfac;
constexpr std::uint32_t EndProgram = 0xbf810000;

constexpr std::array<std::uint32_t, 16> VertexWords{
    0x7e000d05, 0x080200f4, 0x10020300, 0x100202f4, 0x060202f3, 0x060400f3, 0x10040500, 0x060404f3,
    0x7e060280, 0x7e0802f2, 0xf80008cf, 0x04030201, EndProgram, EndProgram, EndProgram, EndProgram,
};

constexpr std::array<std::uint32_t, 16> PixelWords{
    0x7e0402f0, 0x7e0602f0, 0xf0800f08, 0x00610402, 0xbf8c3f70, 0xf800180f, 0x07060504, EndProgram,
    EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram,
};

constexpr std::uint32_t IndexCount = 3;
constexpr std::uint32_t DrawsPerFrame = 64;
constexpr std::uint32_t ControlFrames = 2;
constexpr std::uint32_t TableFrames = 1200;

std::uint32_t low(std::uint64_t address) {
    return static_cast<std::uint32_t>(address >> 8u);
}

std::uint32_t high(std::uint64_t address) {
    return static_cast<std::uint32_t>(address >> 40u);
}

std::uint32_t bits(float value) {
    return std::bit_cast<std::uint32_t>(value);
}

std::array<std::uint32_t, 8> tsharp(std::uint64_t address) {
    const auto base = address >> 8u;
    return {static_cast<std::uint32_t>(base),
            static_cast<std::uint32_t>((base >> 32u) & 0xffu) | (Format8888 << 20u) | (3u << 30u),
            TextureTexels - 1u, 0xfacu | (9u << 28u), 0u, 0u, 0u, 0u};
}

constexpr std::array<std::uint32_t, 4> SamplerWords{0x12u, 0x1000u, 0u, 0u};

void append(std::vector<std::uint32_t>& words, std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    words.push_back(0xc0000000u | (static_cast<std::uint32_t>(payload.size() - 1) << 16u) | (opcode << 8u));
    words.insert(words.end(), payload);
}

std::vector<std::uint32_t> drawWords(std::uint32_t draws) {
    std::vector<std::uint32_t> words;
    const std::pair<std::uint32_t, std::uint32_t> context[]{
        {0x2d5, 0x2000},
        {0x1b3, 0x2}, {0x1b4, 0x2}, {0x1b6, 0}, {0x207, 0}, {0x200, 0x72}, {0x203, 0},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240},
        {0x8e, 0xf}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 9}, {0x1c3, 4}, {0x31c, 0x28628},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, ((Width - 1u) << 14u) | (Height - 1u)},
        {0x3b8, 0x906c000}, {0x1e0, 0},
        {0xc, 0}, {0xd, (Height << 16u) | Width},
        {0x81, 0x80000000}, {0x82, (Height << 16u) | Width},
        {0x90, 0x80000000}, {0x91, (Height << 16u) | Width},
        {0x94, 0x80000000}, {0x95, (Height << 16u) | Width},
        {0x10f, bits(Width / 2.0f)}, {0x110, bits(Width / 2.0f)},
        {0x111, bits(-(Height / 2.0f))}, {0x112, bits(Height / 2.0f)},
        {0x113, bits(0.5f)}, {0x114, bits(0.25f)},
        {0xb4, 0}, {0xb5, bits(1.0f)},
        {0x2fe, 0}, {0x302, 0}, {0x306, 0}, {0x30a, 0},
        {0x318, low(Color)}, {0x390, high(Color)}, {0x292, 2},
        {0x000, 0}, {0x002, 0}, {0x007, ((Height - 1u) << 16u) | (Width - 1u)},
        {0x008, 0}, {0x009, bits(1.0f)}, {0x00a, 0}, {0x00b, 0},
        {0x010, 3}, {0x011, 0},
        {0x012, low(Depth)}, {0x014, low(Depth)}, {0x01a, high(Depth)}, {0x01c, high(Depth)},
        {0x013, 0}, {0x015, 0}, {0x01b, 0}, {0x01d, 0},
    };
    const std::pair<std::uint32_t, std::uint32_t> shader[]{
        {0xc8, low(VertexCode)}, {0xc9, high(VertexCode)}, {0x8b, 1u << 1u}, {0x8c, 0},
        {0x008, low(PixelCode)}, {0x009, high(PixelCode)}, {0x00a, 0}, {0x00b, 16u << 1u},
    };
    std::array<std::uint32_t, 16> user{};
    user[0] = static_cast<std::uint32_t>(Records);
    user[1] = static_cast<std::uint32_t>((Records >> 32u) & 0xffffu) | (RecordBytes << 16u);
    user[2] = RecordCount;
    user[3] = SwizzleXyzw | (Format32UInt << 12u) | (1u << 24u) | (1u << 28u);
    append(words, 0x79, {0x242, 4u});
    for (const auto& [offset, value] : context) append(words, 0x69, {offset, value});
    for (const auto& [offset, value] : shader) append(words, 0x76, {offset, value});
    for (std::uint32_t i = 0; i < user.size(); ++i) append(words, 0x76, {0x00c + i, user[i]});
    for (std::uint32_t i = 0; i < SamplerWords.size(); ++i) append(words, 0x76, {0x00c + 12 + i, SamplerWords[i]});
    append(words, 0x2a, {0});
    for (std::uint32_t draw = 0; draw < draws; ++draw) {
        const auto image = tsharp(Textures + (draw % 2u) * 0x100u);
        for (std::uint32_t i = 0; i < image.size(); ++i) append(words, 0x76, {0x00c + 4 + i, image[i]});
        append(words, 0x27, {IndexCount, static_cast<std::uint32_t>(Indices), static_cast<std::uint32_t>(Indices >> 32u),
                             IndexCount, 0});
    }
    return words;
}

template <typename T, std::size_t Extent>
void write(std::span<std::byte> memory, std::uint64_t address, std::span<const T, Extent> items) {
    const auto offset = address - GuestBase;
    if (offset > memory.size() || items.size_bytes() > memory.size() - offset) {
        throw std::runtime_error("fixture memory write past the guest mapping");
    }
    std::memcpy(memory.data() + offset, items.data(), items.size_bytes());
}

void writeShader(std::span<std::byte> memory, std::uint64_t address, std::uint64_t code, std::uint8_t type,
                 std::span<const std::uint32_t> words) {
    struct Header {
        Shader shader{};
        ShaderUserData user{};
        std::array<ShaderRegister, 4> registers{};
    };
    Header header{};
    header.shader.file_header = 0x34333231;
    header.shader.version = 0x18;
    header.shader.header_size = sizeof(Header);
    header.shader.shader_size = static_cast<std::uint32_t>(words.size_bytes());
    header.shader.code = reinterpret_cast<const void*>(code);
    header.shader.type = type;
    header.shader.user_data = reinterpret_cast<ShaderUserData*>(address + offsetof(Header, user));
    if (type == 1) {
        header.registers = {{{0x008, low(code)}, {0x009, high(code)}, {0x00b, 16u << 1u}, {0x00a, 0}}};
        header.shader.sh_registers = reinterpret_cast<ShaderRegister*>(address + offsetof(Header, registers));
        header.shader.num_sh_registers = static_cast<std::uint8_t>(header.registers.size());
    }
    write(memory, address, std::span<const Header>(&header, 1));
    write(memory, code, words);
}

constexpr std::uint32_t sop2(std::uint32_t op, std::uint32_t sdst, std::uint32_t ssrc1, std::uint32_t ssrc0) {
    return 0x80000000u | (op << 23u) | (sdst << 16u) | (ssrc1 << 8u) | ssrc0;
}

constexpr std::uint32_t smemW0(std::uint32_t op, std::uint32_t sdst, std::uint32_t sbase) {
    return 0xf4000000u | (op << 18u) | (sdst << 6u) | (sbase >> 1u);
}

constexpr std::uint32_t smemW1(std::uint32_t soffset, std::uint32_t offset) {
    return (soffset << 25u) | (offset & 0x1fffffu);
}

constexpr std::array<std::uint32_t, 16> SamplerPixelWords{
    sop2(0x1eu, 13u, 0x80u + 4u, 12u),
    smemW0(0x0au, 12u, 0u),
    smemW1(13u, 0u),
    0xbf8c0000u,
    0x7e0402ffu,
    0x3fa00000u,
    0x7e0602f0u,
    0xf0800f08u,
    0x00610402u,
    0xbf8c3f70u,
    0xf800180fu,
    0x07060504u,
    EndProgram,
    EndProgram,
    EndProgram,
    EndProgram,
};

constexpr std::uint32_t SamplerDrawsPerFrame = 32;

constexpr std::array<std::uint32_t, 20> WidePushPixelWords{
    sop2(0x12u, 16u, 1u, 0u),
    sop2(0x12u, 16u, 2u, 16u),
    sop2(0x12u, 16u, 3u, 16u),
    sop2(0x12u, 16u, 4u, 16u),
    sop2(0x12u, 17u, 6u, 5u),
    sop2(0x12u, 17u, 7u, 17u),
    sop2(0x12u, 17u, 8u, 17u),
    sop2(0x12u, 17u, 9u, 17u),
    sop2(0x12u, 18u, 11u, 10u),
    sop2(0x12u, 18u, 12u, 18u),
    sop2(0x12u, 18u, 13u, 18u),
    0x7e080210u,
    0x7e0a0211u,
    0x7e0c0212u,
    0x7e0e02f2u,
    0xf800180fu,
    0x07060504u,
    EndProgram,
    EndProgram,
    EndProgram,
};

std::vector<std::uint32_t> widePushDrawWords(std::uint32_t draws) {
    std::vector<std::uint32_t> words;
    const std::pair<std::uint32_t, std::uint32_t> context[]{
        {0x2d5, 0x2000},
        {0x1b3, 0x2}, {0x1b4, 0x2}, {0x1b6, 0}, {0x207, 0}, {0x200, 0x72}, {0x203, 0},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240},
        {0x8e, 0xf}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 9}, {0x1c3, 4}, {0x31c, 0x28628},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, ((Width - 1u) << 14u) | (Height - 1u)},
        {0x3b8, 0x906c000}, {0x1e0, 0},
        {0xc, 0}, {0xd, (Height << 16u) | Width},
        {0x81, 0x80000000}, {0x82, (Height << 16u) | Width},
        {0x90, 0x80000000}, {0x91, (Height << 16u) | Width},
        {0x94, 0x80000000}, {0x95, (Height << 16u) | Width},
        {0x10f, bits(Width / 2.0f)}, {0x110, bits(Width / 2.0f)},
        {0x111, bits(-(Height / 2.0f))}, {0x112, bits(Height / 2.0f)},
        {0x113, bits(0.5f)}, {0x114, bits(0.25f)},
        {0xb4, 0}, {0xb5, bits(1.0f)},
        {0x2fe, 0}, {0x302, 0}, {0x306, 0}, {0x30a, 0},
        {0x318, low(Color)}, {0x390, high(Color)}, {0x292, 2},
        {0x000, 0}, {0x002, 0}, {0x007, ((Height - 1u) << 16u) | (Width - 1u)},
        {0x008, 0}, {0x009, bits(1.0f)}, {0x00a, 0}, {0x00b, 0},
        {0x010, 3}, {0x011, 0},
        {0x012, low(Depth)}, {0x014, low(Depth)}, {0x01a, high(Depth)}, {0x01c, high(Depth)},
        {0x013, 0}, {0x015, 0}, {0x01b, 0}, {0x01d, 0},
    };
    const std::pair<std::uint32_t, std::uint32_t> shader[]{
        {0xc8, low(VertexCode)}, {0xc9, high(VertexCode)}, {0x8b, 1u << 1u}, {0x8c, 0},
        {0x008, low(PixelCode)}, {0x009, high(PixelCode)}, {0x00a, 0}, {0x00b, 16u << 1u},
    };
    std::array<std::uint32_t, 14> user{
        0x11223344u, 0x55667788u, 0x22334455u, 0x66778899u, 0u,
        0x33445566u, 0x778899aau, 0x44556677u, 0x8899aabbu, 0u,
        0x13579bdfu, 0x2468ace0u, 0x369cf258u, 0u,
    };
    user[4]  = bits(0.75f) ^ user[0] ^ user[1] ^ user[2] ^ user[3];
    user[9]  = bits(0.50f) ^ user[5] ^ user[6] ^ user[7] ^ user[8];
    user[13] = bits(0.25f) ^ user[10] ^ user[11] ^ user[12];
    append(words, 0x79, {0x242, 4u});
    for (const auto& [offset, value] : context) append(words, 0x69, {offset, value});
    for (const auto& [offset, value] : shader) append(words, 0x76, {offset, value});
    append(words, 0x2a, {0});
    for (std::uint32_t draw = 0; draw < draws; ++draw) {
        for (std::uint32_t i = 0; i < user.size(); ++i) append(words, 0x76, {0x00c + i, user[i]});
        append(words, 0x27, {IndexCount, static_cast<std::uint32_t>(Indices), static_cast<std::uint32_t>(Indices >> 32u),
                             IndexCount, 0});
    }
    return words;
}

void makeWidePushCapture(const std::filesystem::path& path, std::uint32_t draws) {
    using AgcDriver::FrameCallKind;
    auto memory = std::vector<std::byte>(GuestBytes);
    const auto commands = widePushDrawWords(draws);
    writeShader(memory, VertexHeader, VertexCode, 2, VertexWords);
    writeShader(memory, PixelHeader, PixelCode, 1, WidePushPixelWords);
    write(memory, Commands, std::span(commands));
    std::vector<std::uint32_t> depth((5 * Block) / sizeof(std::uint32_t), bits(0.75f));
    write(memory, Depth, std::span<const std::uint32_t>(depth));
    const std::vector<std::byte> pattern(Width * Height * 4u, std::byte{0xa5});
    write(memory, Color, std::span(pattern));
    const std::array<std::uint16_t, IndexCount> indices{0, 1, 2};
    write(memory, Indices, std::span<const std::uint16_t>(indices));

    AgcDriver::FrameCaptureWriter writer(path);
    writer.WriteRange(GuestBase, memory.size(), AgcDriver::FrameRangeKind::Watched, 0, 7);
    const auto snapshot = writer.WriteSnapshot(GuestBase, memory);
    std::uint64_t ordinal = 0;
    const auto emit = [&](AgcDriver::FrameCall call) {
        call.ordinal = ++ordinal;
        call.timeNs = ordinal * 1000u;
        call.thread = 1;
        writer.WriteCall(call);
    };
    emit({.kind = FrameCallKind::RegisterShader, .address = VertexHeader});
    emit({.kind = FrameCallKind::RegisterShader, .address = PixelHeader});
    emit({.kind = FrameCallKind::RegisterVideoOutput, .values = {7}});
    emit({.kind = FrameCallKind::DisplayBuffer, .address = Color,
          .values = {0, 0x8000000022000000ull, Width, Height, 0, 0, 0, 0, 0}});
    emit({.kind = FrameCallKind::FrameStart, .values = {1}});
    emit({.kind = FrameCallKind::Submit, .address = Commands, .size = commands.size()});
    emit({.kind = FrameCallKind::Suspend});
    emit({.kind = FrameCallKind::Flip, .accepted = 1, .cpuFlip = true, .values = {7, UINT64_MAX, 1, 0}});
    emit({.kind = FrameCallKind::End, .accepted = 2});
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\",\"arena_base\":65536,\"arena_bytes\":1082331693056,"
                  "\"start_boundary\":1,\"frames\":1,\"calls\":3,\"prologue_calls\":4,\"ranges\":1,"
                  "\"snapshot_bytes\":" + std::to_string(snapshot) +
                  ",\"unreadable_bytes\":0,\"host_only_sample_bytes\":0,\"warnings\":[]}\n");
}

std::array<std::uint32_t, 8> samplerTsharp(std::uint64_t address) {
    const auto base = address >> 8u;
    return {
        static_cast<std::uint32_t>(base),
        static_cast<std::uint32_t>((base >> 32u) & 0xffu) | (Format8888 << 20u) | (((TextureTexels - 1u) & 3u) << 30u),
        (TextureTexels - 1u) >> 2u,
        SwizzleXyzw | (9u << 28u),
        0u,
        0u,
        0u,
        0u,
    };
}

std::vector<std::uint32_t> samplerDrawWords(std::uint32_t right_sampler_index) {
    std::vector<std::uint32_t> words;
    const std::pair<std::uint32_t, std::uint32_t> context[]{
        {0x2d5, 0x2000},
        {0x1b3, 0x2}, {0x1b4, 0x2}, {0x1b6, 0}, {0x207, 0}, {0x200, 0x72}, {0x203, 0},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240},
        {0x8e, 0xf}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 9}, {0x1c3, 4}, {0x31c, 0x28628},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, ((Width - 1u) << 14u) | (Height - 1u)},
        {0x3b8, 0x906c000}, {0x1e0, 0},
        {0xc, 0}, {0xd, (Height << 16u) | Width},
        {0x81, 0x80000000}, {0x82, (Height << 16u) | Width},
        {0x90, 0x80000000}, {0x91, (Height << 16u) | Width},
        {0x94, 0x80000000}, {0x95, (Height << 16u) | Width},
        {0x10f, bits(Width / 2.0f)}, {0x110, bits(Width / 2.0f)},
        {0x111, bits(-(Height / 2.0f))}, {0x112, bits(Height / 2.0f)},
        {0x113, bits(0.5f)}, {0x114, bits(0.25f)},
        {0xb4, 0}, {0xb5, bits(1.0f)},
        {0x2fe, 0}, {0x302, 0}, {0x306, 0}, {0x30a, 0},
        {0x318, low(Color)}, {0x390, high(Color)}, {0x292, 2},
        {0x000, 0}, {0x002, 0}, {0x007, ((Height - 1u) << 16u) | (Width - 1u)},
        {0x008, 0}, {0x009, bits(1.0f)}, {0x00a, 0}, {0x00b, 0},
        {0x010, 3}, {0x011, 0},
        {0x012, low(Depth)}, {0x014, low(Depth)}, {0x01a, high(Depth)}, {0x01c, high(Depth)},
        {0x013, 0}, {0x015, 0}, {0x01b, 0}, {0x01d, 0},
    };
    const std::pair<std::uint32_t, std::uint32_t> shader[]{
        {0xc8, low(VertexCode)}, {0xc9, high(VertexCode)}, {0x8b, 1u << 1u}, {0x8c, 0},
        {0x008, low(PixelCode)}, {0x009, high(PixelCode)}, {0x00a, 0}, {0x00b, 16u << 1u},
    };
    const auto table_vsharp = std::array<std::uint32_t, 4>{
        static_cast<std::uint32_t>(SamplerTable),
        static_cast<std::uint32_t>((SamplerTable >> 32u) & 0xffffu) | (16u << 16u),
        2u,
        0x0facu,
    };
    const auto image = samplerTsharp(Textures);
    append(words, 0x79, {0x242, 4u});
    for (const auto& [offset, value] : context) append(words, 0x69, {offset, value});
    for (const auto& [offset, value] : shader) append(words, 0x76, {offset, value});
    for (std::uint32_t i = 0; i < table_vsharp.size(); ++i) append(words, 0x76, {0x00c + i, table_vsharp[i]});
    for (std::uint32_t i = 0; i < image.size(); ++i) append(words, 0x76, {0x00c + 4 + i, image[i]});
    append(words, 0x2a, {0});
    for (std::uint32_t pair = 0; pair < SamplerDrawsPerFrame / 2u; ++pair) {
        append(words, 0x76, {0x00c + 12, 0u});
        append(words, 0x69, {0x90, 0x80000000u});
        append(words, 0x69, {0x91, (Height << 16u) | (Width / 2u)});
        append(words, 0x27, {IndexCount, static_cast<std::uint32_t>(Indices), static_cast<std::uint32_t>(Indices >> 32u),
                             IndexCount, 0});

        append(words, 0x76, {0x00c + 12, right_sampler_index});
        append(words, 0x69, {0x90, 0x80000000u | (Width / 2u)});
        append(words, 0x69, {0x91, (Height << 16u) | Width});
        append(words, 0x27, {IndexCount, static_cast<std::uint32_t>(Indices), static_cast<std::uint32_t>(Indices >> 32u),
                             IndexCount, 0});
    }
    return words;
}

void writeCaptureFixture(const std::filesystem::path& path, std::vector<std::byte>& memory,
                         std::span<const std::uint32_t> pixel_words, const std::vector<std::uint32_t>& commands) {
    using AgcDriver::FrameCallKind;
    writeShader(memory, VertexHeader, VertexCode, 2, VertexWords);
    writeShader(memory, PixelHeader, PixelCode, 1, pixel_words);
    write(memory, Commands, std::span(commands));
    std::vector<std::uint32_t> depth((5 * Block) / sizeof(std::uint32_t), bits(0.75f));
    write(memory, Depth, std::span<const std::uint32_t>(depth));
    const std::array<std::uint16_t, IndexCount> indices{0, 1, 2};
    write(memory, Indices, std::span<const std::uint16_t>(indices));

    AgcDriver::FrameCaptureWriter writer(path);
    writer.WriteRange(GuestBase, memory.size(), AgcDriver::FrameRangeKind::Watched, 0, 7);
    const auto snapshot = writer.WriteSnapshot(GuestBase, memory);
    std::uint64_t ordinal = 0;
    const auto emit = [&](AgcDriver::FrameCall call) {
        call.ordinal = ++ordinal;
        call.timeNs = ordinal * 1000u;
        call.thread = 1;
        writer.WriteCall(call);
    };
    emit({.kind = FrameCallKind::RegisterShader, .address = VertexHeader});
    emit({.kind = FrameCallKind::RegisterShader, .address = PixelHeader});
    emit({.kind = FrameCallKind::RegisterVideoOutput, .values = {7}});
    emit({.kind = FrameCallKind::DisplayBuffer, .address = Color,
          .values = {0, 0x8000000022000000ull, Width, Height, 0, 0, 0, 0, 0}});
    emit({.kind = FrameCallKind::FrameStart, .values = {1}});
    emit({.kind = FrameCallKind::Submit, .address = Commands, .size = commands.size()});
    emit({.kind = FrameCallKind::Suspend});
    emit({.kind = FrameCallKind::Flip, .accepted = 1, .cpuFlip = true, .values = {7, UINT64_MAX, 1, 0}});
    emit({.kind = FrameCallKind::End, .accepted = 2});
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\",\"arena_base\":65536,\"arena_bytes\":1082331693056,"
                  "\"start_boundary\":1,\"frames\":1,\"calls\":3,\"prologue_calls\":4,\"ranges\":1,"
                  "\"snapshot_bytes\":" + std::to_string(snapshot) +
                  ",\"unreadable_bytes\":0,\"host_only_sample_bytes\":0,\"warnings\":[]}\n");
}

void makeSamplerCapture(const std::filesystem::path& path, std::uint32_t right_sampler_index) {
    auto memory = std::vector<std::byte>(GuestBytes);
    const auto commands = samplerDrawWords(right_sampler_index);
    const std::array<std::uint32_t, 8> samplers{
        0x10u, 0x1000u, 0u, 0u,
        0x12u, 0x1000u, 0u, 0u,
    };
    write(memory, SamplerTable, std::span<const std::uint32_t>(samplers));
    std::vector<std::uint32_t> texels(TextureTexels);
    for (std::uint32_t texel = 0; texel < TextureTexels; ++texel) {
        texels[texel] = texel < TextureTexels / 2u ? 0xff00ff00u : 0xffff00ffu;
    }
    write(memory, Textures, std::span<const std::uint32_t>(texels));
    writeCaptureFixture(path, memory, SamplerPixelWords, commands);
}

void makeCapture(const std::filesystem::path& path, std::uint32_t draws) {
    auto memory = std::vector<std::byte>(GuestBytes);
    const auto commands = drawWords(draws);
    std::array<std::uint32_t, RecordCount * RecordBytes / sizeof(std::uint32_t)> records{};
    records[0] = bits(0.25f);
    records[RecordBytes / sizeof(std::uint32_t)] = bits(1.0f);
    write(memory, Records, std::span<const std::uint32_t>(records));
    for (std::uint32_t i = 0; i < 2u; ++i) {
        std::vector<std::uint32_t> texels(TextureTexels);
        for (std::uint32_t texel = 0; texel < TextureTexels; ++texel) {
            texels[texel] = 0xff000000u | ((0x9e3779b9u * (texel + 1u + i * 97u)) & 0x00ffffffu);
        }
        write(memory, Textures + i * 0x100u, std::span<const std::uint32_t>(texels));
    }
    writeCaptureFixture(path, memory, PixelWords, commands);
}

std::string readFile(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::string quote(const std::filesystem::path& path) {
    return "\"" + path.string() + "\"";
}

void setVariable(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

struct Replay {
    bool completed = false;
    std::string log;
    std::string frame;
};

template <typename CaptureFn>
Replay runReplay(const std::filesystem::path& tool, const std::filesystem::path& root, const char* phase,
                 const char* mode, std::uint32_t frames, CaptureFn&& capture_fn) {
    const auto run = root / phase;
    std::filesystem::create_directories(run / "app0" / "sce_sys");
    {
        std::ofstream param(run / "app0" / "sce_sys" / "param.json", std::ios::binary | std::ios::trunc);
        param << "{\"titleId\":\"GTBL00001\",\"appVersion\":\"01.00\"}\n";
        if (!param) throw std::runtime_error("could not write synthetic title metadata");
    }
    capture_fn(run / "capture");
    setVariable("KYTY_TABLE_XPR", mode);
    const auto log = run / "replay.log";
    const auto images = run / "frames";
    const auto command = quote(tool) + " " + quote(run / "capture") + " --strict --no-synthesize --repeat " +
                         std::to_string(frames) + " --frames " + quote(images) + " > " + quote(log) + " 2>&1";
    const auto previous = std::filesystem::current_path();
    std::filesystem::current_path(run);
    std::fflush(nullptr);
#ifdef _WIN32
    const int status = std::system(('"' + command + '"').c_str());
#else
    const int status = std::system(command.c_str());
#endif
    std::filesystem::current_path(previous);
    Replay result;
    result.log = readFile(log);
    std::filesystem::path last;
    long                  last_index = -1;
    if (std::filesystem::is_directory(images)) {
        const std::regex name(R"(replay-(\d+)\.bmp)");
        for (const auto& entry : std::filesystem::directory_iterator(images)) {
            std::smatch match;
            const auto  file = entry.path().filename().string();
            if (std::regex_match(file, match, name) && std::stol(match[1].str()) > last_index) {
                last_index = std::stol(match[1].str());
                last       = entry.path();
            }
        }
    }
    if (!last.empty()) result.frame = readFile(last);
    result.completed = status == 0 && !result.frame.empty();
    return result;
}

Replay replay(const std::filesystem::path& tool, const std::filesystem::path& root, const char* phase, const char* mode,
              std::uint32_t frames) {
    return runReplay(tool, root, phase, mode, frames, [](const std::filesystem::path& capture) {
        makeCapture(capture, DrawsPerFrame);
    });
}

Replay replaySampler(const std::filesystem::path& tool, const std::filesystem::path& root, const char* phase,
                     const char* mode, std::uint32_t frames, std::uint32_t right_sampler_index) {
    return runReplay(tool, root, phase, mode, frames, [right_sampler_index](const std::filesystem::path& capture) {
        makeSamplerCapture(capture, right_sampler_index);
    });
}

Replay replayWidePush(const std::filesystem::path& tool, const std::filesystem::path& root, const char* phase,
                      const char* mode, std::uint32_t frames) {
    return runReplay(tool, root, phase, mode, frames, [](const std::filesystem::path& capture) {
        makeWidePushCapture(capture, DrawsPerFrame);
    });
}

template <typename T>
T readAt(const std::string& bytes, std::size_t offset) {
    T value{};
    if (offset + sizeof(T) <= bytes.size()) std::memcpy(&value, bytes.data() + offset, sizeof(T));
    return value;
}

bool halfUniformAndDistinct(const std::string& bmp) {
    if (bmp.size() < 54 || bmp[0] != 'B' || bmp[1] != 'M') return false;
    const auto offset = readAt<std::uint32_t>(bmp, 10);
    const auto width = readAt<std::int32_t>(bmp, 18);
    const auto height = readAt<std::int32_t>(bmp, 22);
    const auto depth = readAt<std::uint16_t>(bmp, 28);
    const auto rows = static_cast<std::uint32_t>(height < 0 ? -height : height);
    if (depth != 32 || width != static_cast<std::int32_t>(Width) || rows != Height ||
        offset + Width * Height * 4u > bmp.size())
        return false;
    const auto* data = bmp.data() + offset;
    const std::string_view black("\x00\x00\x00\xff", 4);
    std::string_view left;
    std::string_view right;
    for (std::uint32_t y = 0; y < Height; ++y) {
        for (std::uint32_t x = 0; x < Width; ++x) {
            const auto texel = std::string_view(data + (y * Width + x) * 4u, 4u);
            if (texel == black) continue;
            auto& expected = x < Width / 2u ? left : right;
            if (expected.empty()) expected = texel;
            if (texel != expected) return false;
        }
    }
    return !left.empty() && !right.empty() && left != right;
}

void printTail(const std::string& log) {
    constexpr std::size_t TailBytes = 4000;
    std::cerr << (log.size() > TailBytes ? log.substr(log.size() - TailBytes) : log) << '\n';
}

std::uint64_t tableDraws(const std::string& log) {
    const std::regex summary(R"(drawn by the table (\d+))");
    std::uint64_t drawn = 0;
    for (auto match = std::sregex_iterator(log.begin(), log.end(), summary); match != std::sregex_iterator(); ++match) {
        drawn += std::stoull((*match)[1].str());
    }
    return drawn;
}

}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: kyty_shim_table_pixel_set_tests <agc_frame_replay>");
        const auto tool = std::filesystem::absolute(argv[1]);
        const auto root = std::filesystem::temp_directory_path() /
                          ("kyty-table-pixel-set-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        setVariable("ANYPS5_NO_SHADER_CACHE", "1");
        const auto require = [&](bool condition, const char* message, const Replay& result) {
            if (condition) return;
            std::cerr << "table pixel set replay files: " << root << '\n';
            printTail(result.log);
            throw std::runtime_error(message);
        };
        const auto control = replay(tool, root, "control", "0", ControlFrames);
        if (!control.completed) {
            const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
            std::cerr << "the control replay did not complete" << (required ? "" : "; skipping (no usable Vulkan device?)") << '\n';
            printTail(control.log);
            return required ? 1 : 77;
        }
        require(tableDraws(control.log) == 0, "the control replay must not draw through the table", control);
        const auto table = replay(tool, root, "table", "2", TableFrames);
        require(table.completed && table.frame == control.frame,
                "the draws served by the table must give the frame of the normal path", table);
        const auto drawn = tableDraws(table.log);
        require(drawn != 0, "the indexed draws must be served by the table", table);
        require(table.log.find("image set refused") == std::string::npos,
                "the table must bind the pixel set of its draws", table);
        std::cout << "table draws " << drawn << '\n';

        const auto sampler_control = replaySampler(tool, root, "sampler-control", "0", ControlFrames, 1u);
        require(sampler_control.completed && tableDraws(sampler_control.log) == 0,
                "the dynamic sampler control replay must complete without the table", sampler_control);
        require(halfUniformAndDistinct(sampler_control.frame),
                "the dynamic sampler control replay must distinguish wrap and clamp halves", sampler_control);
        const auto sampler_table = replaySampler(tool, root, "sampler-table", "2", TableFrames, 1u);
        require(sampler_table.completed && sampler_table.frame == sampler_control.frame,
                "dynamic sampler table draws must match normal path pixels", sampler_table);
        const auto sampler_drawn = tableDraws(sampler_table.log);
        require(sampler_drawn != 0, "dynamic sampler draws must be served by the table", sampler_table);
        require(sampler_table.log.find("a sampler descriptor table mode cannot evaluate") == std::string::npos,
                "dynamic sampler descriptor must not fail table evaluation", sampler_table);
        require(sampler_table.log.find("image set refused") == std::string::npos,
                "dynamic sampler table must not refuse its image set", sampler_table);

        const auto oob_control = replaySampler(tool, root, "sampler-oob-control", "0", ControlFrames, 2u);
        require(oob_control.completed, "out-of-bounds dynamic sampler control must complete", oob_control);
        const auto oob_table = replaySampler(tool, root, "sampler-oob-table", "2", 120u, 2u);
        require(oob_table.completed && oob_table.frame == oob_control.frame,
                "out-of-bounds dynamic sampler table fallback must preserve normal pixels", oob_table);
        std::cout << "sampler table draws " << sampler_drawn << '\n';

        const auto wide_control = replayWidePush(tool, root, "wide-push-control", "0", ControlFrames);
        require(wide_control.completed && tableDraws(wide_control.log) == 0,
                "wide push control replay must complete without the table", wide_control);
        const auto wide_table = replayWidePush(tool, root, "wide-push-table", "2", TableFrames);
        require(wide_table.completed && wide_table.frame == wide_control.frame,
                "repacked wide push-data table draws must match normal path pixels", wide_table);
        const auto wide_drawn = tableDraws(wide_table.log);
        require(wide_drawn != 0, "wide push-data draws must be repacked and served by the table", wide_table);
        require(wide_table.log.find("program cannot draw: no push data") == std::string::npos,
                "wide push-data pair must not be refused for push data", wide_table);
        std::cout << "wide push table draws " << wide_drawn << '\n';

        if (std::getenv("APS5_REPLAY_KEEP_ARTIFACTS") == nullptr) {
            std::filesystem::remove_all(root);
        } else {
            std::cout << "table pixel set replay files: " << root << '\n';
        }
        std::cout << "kyty_shim_table_pixel_set: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
