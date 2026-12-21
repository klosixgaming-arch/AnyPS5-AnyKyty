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
constexpr std::uint64_t Srt0 = GuestBase + 0x2000;
constexpr std::uint64_t Srt1 = GuestBase + 0x2100;
constexpr std::uint64_t VbufTable = GuestBase + 0x3000;
constexpr std::uint64_t Vbuf0 = GuestBase + 0x4000;
constexpr std::uint64_t Vbuf1 = GuestBase + 0x4400;
constexpr std::uint64_t Depth = GuestBase + Block;
constexpr std::uint64_t Color = GuestBase + 6 * Block;
constexpr std::uint64_t Indices = GuestBase + 13 * Block;
constexpr std::uint64_t GuestBytes = 14 * Block;
constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 4;
constexpr std::uint32_t Half = Width / 2u;
constexpr std::uint32_t ModeControl = 0x240;
constexpr std::uint32_t ColorInfo = 0x28628;
constexpr std::uint32_t IndexCount = 3;
constexpr std::uint32_t PairsPerFrame = 16;
constexpr std::uint32_t ControlFrames = 2;
constexpr std::uint32_t TableFrames = 1200;

constexpr std::uint32_t Sop2(std::uint32_t op, std::uint32_t sdst, std::uint32_t ssrc1, std::uint32_t ssrc0) {
    return 0x80000000u | (op << 23u) | (sdst << 16u) | (ssrc1 << 8u) | ssrc0;
}

constexpr std::uint32_t Sopc(std::uint32_t op, std::uint32_t ssrc1, std::uint32_t ssrc0) {
    return 0xbf000000u | (op << 16u) | (ssrc1 << 8u) | ssrc0;
}

constexpr std::uint32_t SmemW0(std::uint32_t op, std::uint32_t sdst, std::uint32_t sbase) {
    return 0xf4000000u | (op << 18u) | (sdst << 6u) | (sbase >> 1u);
}

constexpr std::uint32_t SmemW1(std::uint32_t soffset, std::uint32_t offset) {
    return (soffset << 25u) | (offset & 0x1fffffu);
}

constexpr std::uint32_t MubufW0(std::uint32_t op, bool idxen, std::uint32_t offset) {
    return 0xe0000000u | (op << 18u) | (idxen ? (1u << 13u) : 0u) | (offset & 0xfffu);
}

constexpr std::uint32_t MubufW1(std::uint32_t soffset, std::uint32_t srsrc, std::uint32_t vdata, std::uint32_t vaddr) {
    return (soffset << 24u) | ((srsrc >> 2u) << 16u) | (vdata << 8u) | vaddr;
}

constexpr std::uint32_t ExpW0(std::uint32_t target, std::uint32_t en, bool done) {
    return 0xf8000000u | (done ? (1u << 11u) : 0u) | (target << 4u) | en;
}

constexpr std::uint32_t ExpW1(std::uint32_t v0, std::uint32_t v1, std::uint32_t v2, std::uint32_t v3) {
    return (v3 << 24u) | (v2 << 16u) | (v1 << 8u) | v0;
}

constexpr std::array<std::uint32_t, 35> VertexWords{
    SmemW0(0x00u, 4u, 8u),
    SmemW1(0x7du, 0u),
    0xbf8c0000u,
    Sop2(0x0eu, 5u, 0x80u + 0x1fu, 4u),
    Sop2(0x1eu, 5u, 0x80u + 4u, 5u),
    SmemW0(0x02u, 12u, 10u),
    SmemW1(5u, 0u),
    Sop2(0x27u, 6u, 0xffu, 4u),
    0x00070007u,
    Sop2(0x1eu, 7u, 0x80u + 12u, 6u),
    0xbf8c0000u,
    Sop2(0x0eu, 0u, 0xffu, 15u),
    0xfff80fffu,
    Sop2(0x10u, 0u, 7u, 0u),
    Sopc(0x06u, 0x80u, 6u),
    Sop2(0x0au, 15u, 0u, 15u),
    MubufW0(0x03u, true, 0u),
    MubufW1(0x80u, 12u, 8u, 0u),
    0x7e000d05u, 0x080200f4u, 0x10020300u, 0x100202f6u, 0x060202f3u, 0x060400f3u, 0x10040500u, 0x100404f4u,
    0x060404f3u, 0x7e060280u, 0x7e0802f2u,
    0xbf8c0000u,
    ExpW0(32u, 0xfu, false),
    ExpW1(8u, 9u, 10u, 11u),
    ExpW0(12u, 0xfu, true),
    ExpW1(1u, 2u, 3u, 4u),
    0xbf810000u,
};

constexpr std::array<std::uint32_t, 9> PixelWords{
    0xc80e0402, 0x100606f0, 0x7e0402ff, 0x3e800000, 0x7e0802f2, 0x7e0a0280, 0xf800180f, 0x05040302, 0xbf810000,
};

constexpr std::array<std::uint8_t, 4> LeftTexel{255, 0, 137, 255};
constexpr std::array<std::uint8_t, 4> RightTexel{255, 188, 137, 255};
static_assert(LeftTexel != RightTexel);

std::uint32_t low(std::uint64_t address) {
    return static_cast<std::uint32_t>(address >> 8u);
}

std::uint32_t high(std::uint64_t address) {
    return static_cast<std::uint32_t>(address >> 40u);
}

std::uint32_t bits(float value) {
    return std::bit_cast<std::uint32_t>(value);
}

void append(std::vector<std::uint32_t>& words, std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    words.push_back(0xc0000000u | (static_cast<std::uint32_t>(payload.size() - 1) << 16u) | (opcode << 8u));
    words.insert(words.end(), payload);
}

std::vector<std::uint32_t> drawWords() {
    std::vector<std::uint32_t> words;
    const std::pair<std::uint32_t, std::uint32_t> context[]{
        {0x2d5, 0x2000},
        {0x1b3, 0x2}, {0x1b4, 0x2}, {0x1b6, 2}, {0x191, 0x0}, {0x192, 0x400}, {0x207, 0}, {0x200, 0x72}, {0x203, 0},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000},
        {0x8e, 0xf}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 9}, {0x1c3, 4},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, ((Width - 1u) << 14u) | (Height - 1u)},
        {0x3b8, 0x906c000}, {0x1e0, 0},
        {0xc, 0}, {0xd, (Height << 16u) | Width},
        {0x81, 0x80000000}, {0x82, (Height << 16u) | Width},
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
        {0xc8, low(VertexCode)}, {0xc9, high(VertexCode)}, {0x8b, 4u << 1u}, {0x8c, 0},
        {0x008, low(PixelCode)}, {0x009, high(PixelCode)}, {0x00a, 0}, {0x00b, 16u << 1u},
    };
    append(words, 0x79, {0x242, 4u});
    for (const auto& [offset, value] : context) append(words, 0x69, {offset, value});
    for (const auto& [offset, value] : shader) append(words, 0x76, {offset, value});
    append(words, 0x2a, {0});
    append(words, 0x69, {0x205, ModeControl});
    append(words, 0x69, {0x31c, ColorInfo});
    append(words, 0x76, {0x8e, static_cast<std::uint32_t>(VbufTable)});
    append(words, 0x76, {0x8f, static_cast<std::uint32_t>(VbufTable >> 32u)});
    for (std::uint32_t pair = 0; pair < PairsPerFrame; ++pair) {
        append(words, 0x76, {0x8c, static_cast<std::uint32_t>(Srt0)});
        append(words, 0x76, {0x8d, static_cast<std::uint32_t>(Srt0 >> 32u)});
        append(words, 0x69, {0x90, 0x80000000u});
        append(words, 0x69, {0x91, (Height << 16u) | Half});
        append(words, 0x27, {IndexCount, static_cast<std::uint32_t>(Indices), static_cast<std::uint32_t>(Indices >> 32u),
                             IndexCount, 0});

        append(words, 0x76, {0x8c, static_cast<std::uint32_t>(Srt1)});
        append(words, 0x76, {0x8d, static_cast<std::uint32_t>(Srt1 >> 32u)});
        append(words, 0x69, {0x90, 0x80000000u | Half});
        append(words, 0x69, {0x91, (Height << 16u) | Width});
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

std::array<std::uint32_t, 4> makeVsharp(std::uint64_t base, std::uint32_t stride, std::uint32_t records,
                                        std::uint32_t format) {
    return {
        static_cast<std::uint32_t>(base),
        static_cast<std::uint32_t>((base >> 32u) & 0xffffu) | (stride << 16u),
        records,
        0x0facu | (format << 12u),
    };
}

void writeVertices(std::span<std::byte> memory, std::uint64_t address, float r, float g, float b, float a) {
    const std::array<float, 12> verts{
        r, g, b, a,
        r, g, b, a,
        r, g, b, a,
    };
    write(memory, address, std::span<const float>(verts));
}

void makeCapture(const std::filesystem::path& path) {
    using AgcDriver::FrameCallKind;
    auto memory = std::vector<std::byte>(GuestBytes);
    const auto commands = drawWords();
    writeShader(memory, VertexHeader, VertexCode, 2, VertexWords);
    writeShader(memory, PixelHeader, PixelCode, 1, PixelWords);
    write(memory, Commands, std::span(commands));

    const std::array<std::uint32_t, 1> srt0{1u | (77u << 7u)};
    const std::array<std::uint32_t, 1> srt1{2u};
    write(memory, Srt0, std::span<const std::uint32_t>(srt0));
    write(memory, Srt1, std::span<const std::uint32_t>(srt1));

    std::array<std::uint32_t, 12> table{};
    const auto v0 = makeVsharp(Vbuf0, 16u, 3u, 0u);
    const auto v1 = makeVsharp(Vbuf1, 16u, 3u, 77u);
    std::memcpy(table.data() + 4, v0.data(), sizeof(v0));
    std::memcpy(table.data() + 8, v1.data(), sizeof(v1));
    write(memory, VbufTable, std::span<const std::uint32_t>(table));
    writeVertices(memory, Vbuf0, 0.0f, 1.0f, 0.0f, 1.0f);
    writeVertices(memory, Vbuf1, 1.0f, 0.0f, 1.0f, 1.0f);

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
    std::string color;
};

template <typename T>
T at(const std::string& bytes, std::size_t offset) {
    T value{};
    if (offset + sizeof(T) <= bytes.size()) std::memcpy(&value, bytes.data() + offset, sizeof(T));
    return value;
}

std::string pixels(const std::string& bmp) {
    if (bmp.size() < 54 || bmp[0] != 'B' || bmp[1] != 'M') return {};
    const auto offset = at<std::uint32_t>(bmp, 10);
    const auto width = at<std::int32_t>(bmp, 18);
    const auto height = at<std::int32_t>(bmp, 22);
    const auto depth = at<std::uint16_t>(bmp, 28);
    const auto rows = static_cast<std::uint32_t>(height < 0 ? -height : height);
    if (depth != 32 || width != static_cast<std::int32_t>(Width) || rows != Height ||
        offset + Width * Height * 4u > bmp.size())
        return {};
    std::string result(Width * Height * 4u, '\0');
    for (std::uint32_t y = 0; y < Height; ++y) {
        const auto source = height < 0 ? y : Height - 1u - y;
        std::memcpy(result.data() + y * Width * 4u, bmp.data() + offset + source * Width * 4u, Width * 4u);
    }
    return result;
}

Replay replay(const std::filesystem::path& tool, const std::filesystem::path& root, const char* phase, const char* mode,
              std::uint32_t frames) {
    const auto run = root / phase;
    std::filesystem::create_directories(run / "app0" / "sce_sys");
    {
        std::ofstream param(run / "app0" / "sce_sys" / "param.json", std::ios::binary | std::ios::trunc);
        param << "{\"titleId\":\"GTDV00001\",\"appVersion\":\"01.00\"}\n";
        if (!param) throw std::runtime_error("could not write synthetic title metadata");
    }
    makeCapture(run / "capture");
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
    long last_index = -1;
    if (std::filesystem::is_directory(images)) {
        const std::regex name(R"(replay-(\d+)\.bmp)");
        for (const auto& entry : std::filesystem::directory_iterator(images)) {
            std::smatch match;
            const auto file = entry.path().filename().string();
            if (std::regex_match(file, match, name) && std::stol(match[1].str()) > last_index) {
                last_index = std::stol(match[1].str());
                last = entry.path();
            }
        }
    }
    if (!last.empty()) result.color = pixels(readFile(last));
    result.completed = status == 0 && result.color.size() == Width * Height * 4u;
    return result;
}

bool halfIs(const Replay& result, std::uint32_t left, std::uint32_t right, const std::array<std::uint8_t, 4>& texel) {
    for (std::uint32_t y = 0; y < Height; ++y) {
        for (std::uint32_t x = left; x < right; ++x) {
            for (std::uint32_t c = 0; c < 4u; ++c) {
                if (static_cast<std::uint8_t>(result.color[(y * Width + x) * 4u + c]) != texel[c]) return false;
            }
        }
    }
    return true;
}

std::string texelAt(const Replay& result, std::uint32_t x) {
    std::ostringstream text;
    for (std::uint32_t c = 0; c < 4u && x * 4u + c < result.color.size(); ++c)
        text << (c == 0 ? "" : ",") << static_cast<unsigned>(static_cast<std::uint8_t>(result.color[x * 4u + c]));
    return text.str();
}

struct Summary {
    std::uint64_t normal = 0;
    std::uint64_t table = 0;
    std::uint64_t refused = 0;
    std::uint64_t lines = 0;
    std::uint64_t last_frames = 0;
    std::uint64_t last_normal = 0;
    std::uint64_t last_table = 0;
    std::uint64_t last_refused = 0;
};

Summary tableSummary(const std::string& log) {
    const std::regex line(R"((\d+) frames: draws: normal path (\d+) .*?drawn by the table (\d+) .*?refused (\d+))");
    Summary summary;
    for (auto match = std::sregex_iterator(log.begin(), log.end(), line); match != std::sregex_iterator(); ++match) {
        summary.last_frames = std::stoull((*match)[1].str());
        summary.last_normal = std::stoull((*match)[2].str());
        summary.last_table = std::stoull((*match)[3].str());
        summary.last_refused = std::stoull((*match)[4].str());
        summary.normal += summary.last_normal;
        summary.table += summary.last_table;
        summary.refused += summary.last_refused;
        ++summary.lines;
    }
    return summary;
}

void printTail(const std::string& log) {
    constexpr std::size_t TailBytes = 4000;
    std::cerr << (log.size() > TailBytes ? log.substr(log.size() - TailBytes) : log) << '\n';
}

}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: kyty_shim_table_dynamic_vfetch_draw_tests <agc_frame_replay>");
        const auto tool = std::filesystem::absolute(argv[1]);
        const auto root = std::filesystem::temp_directory_path() /
                          ("kyty-table-dynamic-vfetch-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        setVariable("ANYPS5_NO_SHADER_CACHE", "1");
        const auto require = [&](bool condition, const std::string& message, const Replay& result) {
            if (condition) return;
            std::cerr << "table dynamic vfetch replay files: " << root << '\n';
            std::cerr << "left texel " << texelAt(result, 0) << ", right texel " << texelAt(result, Width - 1u) << '\n';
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
        require(tableSummary(control.log).table == 0, "the control replay must not draw through the table", control);
        require(halfIs(control, 0, Half, LeftTexel), "the normal path must draw expected texel on the left half", control);
        require(halfIs(control, Half, Width, RightTexel), "the normal path must draw expected texel on the right half", control);
        const auto table = replay(tool, root, "table", "2", TableFrames);
        require(table.completed, "the table replay must complete", table);
        const auto summary = tableSummary(table.log);
        require(summary.lines != 0 && summary.last_frames != 0 &&
                    summary.last_table + PairsPerFrame >= summary.last_frames * (PairsPerFrame - 1u),
                "dynamic vfetch draws must be served by the table", table);
        require(table.log.find("table: evaluation") == std::string::npos,
                "dynamic vfetch table evaluation must not fail", table);
        require(table.log.find("another V# specialization") == std::string::npos,
                "dynamic vfetch V# specialization must match", table);
        require(halfIs(table, 0, Half, LeftTexel), "the table draw must draw expected texel on the left half", table);
        require(halfIs(table, Half, Width, RightTexel), "the table draw must draw expected texel on the right half", table);
        require(table.color == control.color, "the table must draw the exact bytes of the normal path", table);
        std::cout << "table draws " << summary.table << ", normal draws " << summary.normal << ", last_refused " << summary.last_refused << '\n';
        if (std::getenv("APS5_REPLAY_KEEP_ARTIFACTS") == nullptr) {
            std::filesystem::remove_all(root);
        } else {
            std::cout << "table dynamic vfetch replay files: " << root << '\n';
        }
        std::cout << "kyty_shim_table_dynamic_vfetch_draw: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
