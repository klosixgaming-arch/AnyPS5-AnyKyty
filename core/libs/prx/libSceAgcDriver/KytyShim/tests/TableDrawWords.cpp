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
constexpr std::uint64_t Depth = GuestBase + Block;
constexpr std::uint64_t Color = GuestBase + 6 * Block;
constexpr std::uint64_t Indices = GuestBase + 13 * Block;
constexpr std::uint64_t GuestBytes = 14 * Block;
constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 4;
constexpr std::uint32_t Half = Width / 2u;
constexpr std::uint32_t ModeControl = 0x240;
constexpr std::uint32_t ProvokingLast = 1u << 19u;
constexpr std::uint32_t ColorInfo = 0x28628;
constexpr std::uint32_t ReversedAlternateSwap = 3u << 11u;
constexpr std::uint32_t IndexCount = 3;
constexpr std::uint32_t PairsPerFrame = 16;
constexpr std::uint32_t ControlFrames = 2;
constexpr std::uint32_t TableFrames = 1200;
constexpr std::uint64_t ShiftedIndices = Indices + 0x100;
constexpr std::uint32_t VgtObjectIdReg = 0x248;
constexpr std::uint32_t GeIndxOffsetReg = 0x24a;

constexpr std::array<std::uint32_t, 16> VertexWords{
    0x7e000d05, 0x080200f4, 0x10020300, 0x100202f6, 0x060202f3, 0x060400f3, 0x10040500, 0x100404f4,
    0x060404f3, 0x7e060280, 0x7e0802f2, 0xf800020f, 0x00000000, 0xf80008cf, 0x04030201, 0xbf810000,
};

constexpr std::array<std::uint32_t, 9> PixelWords{
    0xc80e0402, 0x100606f0, 0x7e0402ff, 0x3e800000, 0x7e0802f2, 0x7e0a0280, 0xf800180f, 0x05040302, 0xbf810000,
};

constexpr std::array<std::uint8_t, 4> FirstVertexStandard{255, 0, 137, 255};
constexpr std::array<std::uint8_t, 4> LastVertexReversedAlternate{255, 137, 0, 255};

struct Draw {
    bool provoking_last = false;
    bool reversed_swap = false;
    std::uint32_t left = 0;
    std::uint32_t right = 0;
};

constexpr std::array<Draw, 2> Pair{{{false, false, 0, Half}, {true, true, Half, Width}}};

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
        {0xc8, low(VertexCode)}, {0xc9, high(VertexCode)}, {0x8b, 1u << 1u}, {0x8c, 0},
        {0x008, low(PixelCode)}, {0x009, high(PixelCode)}, {0x00a, 0}, {0x00b, 16u << 1u},
    };
    append(words, 0x79, {0x242, 4u});
    for (const auto& [offset, value] : context) append(words, 0x69, {offset, value});
    for (const auto& [offset, value] : shader) append(words, 0x76, {offset, value});
    append(words, 0x2a, {0});
    for (std::uint32_t pair = 0; pair < PairsPerFrame; ++pair) {
        const std::uint32_t strip = (pair & 3u) * (Half / 4u);
        for (const auto& draw : Pair) {
            const std::uint32_t left = draw.left + strip;
            const std::uint32_t right = left + (Half / 4u);
            append(words, 0x69, {0x205, ModeControl | (draw.provoking_last ? ProvokingLast : 0u)});
            append(words, 0x69, {0x31c, ColorInfo | (draw.reversed_swap ? ReversedAlternateSwap : 0u)});
            append(words, 0x69, {0x90, 0x80000000u | left});
            append(words, 0x69, {0x91, (Height << 16u) | right});
            append(words, 0x79, {VgtObjectIdReg, pair * 4u + (draw.provoking_last ? 2u : 0u)});
            append(words, 0x79, {GeIndxOffsetReg, 0u});
            append(words, 0x27, {IndexCount, static_cast<std::uint32_t>(Indices), static_cast<std::uint32_t>(Indices >> 32u),
                                 IndexCount, 0});
            append(words, 0x79, {VgtObjectIdReg, pair * 4u + (draw.provoking_last ? 3u : 1u)});
            append(words, 0x79, {GeIndxOffsetReg, static_cast<std::uint32_t>(-3)});
            append(words, 0x27, {IndexCount, static_cast<std::uint32_t>(ShiftedIndices),
                                 static_cast<std::uint32_t>(ShiftedIndices >> 32u), IndexCount, 0});
        }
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

void makeCapture(const std::filesystem::path& path) {
    using AgcDriver::FrameCallKind;
    auto memory = std::vector<std::byte>(GuestBytes);
    const auto commands = drawWords();
    writeShader(memory, VertexHeader, VertexCode, 2, VertexWords);
    writeShader(memory, PixelHeader, PixelCode, 1, PixelWords);
    write(memory, Commands, std::span(commands));
    std::vector<std::uint32_t> depth((5 * Block) / sizeof(std::uint32_t), bits(0.75f));
    write(memory, Depth, std::span<const std::uint32_t>(depth));
    const std::vector<std::byte> pattern(Width * Height * 4u, std::byte{0xa5});
    write(memory, Color, std::span(pattern));
    const std::array<std::uint16_t, IndexCount> indices{0, 0, 0};
    write(memory, Indices, std::span<const std::uint16_t>(indices));
    const std::array<std::uint16_t, IndexCount> shifted_indices{3, 4, 5};
    write(memory, ShiftedIndices, std::span<const std::uint16_t>(shifted_indices));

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
        param << "{\"titleId\":\"GTDW00001\",\"appVersion\":\"01.00\"}\n";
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
    std::uint64_t continued = 0;
    std::uint64_t lines = 0;
    std::uint64_t last_frames = 0;
    std::uint64_t last_normal = 0;
    std::uint64_t last_table = 0;
    std::uint64_t last_continued = 0;
};

Summary tableSummary(const std::string& log) {
    const std::regex line(R"((\d+) frames: draws: normal path (\d+) .*?drawn by the table (\d+) \(continued (\d+))");
    Summary summary;
    for (auto match = std::sregex_iterator(log.begin(), log.end(), line); match != std::sregex_iterator(); ++match) {
        summary.last_frames = std::stoull((*match)[1].str());
        summary.last_normal = std::stoull((*match)[2].str());
        summary.last_table = std::stoull((*match)[3].str());
        summary.last_continued = std::stoull((*match)[4].str());
        summary.normal += summary.last_normal;
        summary.table += summary.last_table;
        summary.continued += summary.last_continued;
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
        if (argc != 2) throw std::runtime_error("usage: kyty_shim_table_draw_words_tests <agc_frame_replay>");
        const auto tool = std::filesystem::absolute(argv[1]);
        const auto root = std::filesystem::temp_directory_path() /
                          ("kyty-table-draw-words-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        setVariable("ANYPS5_NO_SHADER_CACHE", "1");
        const auto require = [&](bool condition, const std::string& message, const Replay& result) {
            if (condition) return;
            std::cerr << "table draw words replay files: " << root << '\n';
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
        require(halfIs(control, 0, Half, FirstVertexStandard),
                "the normal path exports the flat input of the first vertex in the standard component order", control);
        require(halfIs(control, Half, Width, LastVertexReversedAlternate),
                "the normal path exports the flat input of the last vertex in the reversed alternate component order",
                control);
        const auto table = replay(tool, root, "table", "2", TableFrames);
        require(table.completed, "the table replay must complete", table);
        const auto summary = tableSummary(table.log);
        require(summary.lines != 0 && summary.last_frames != 0 &&
                    summary.last_table * 4u >= summary.last_frames * 4u * PairsPerFrame * 3u,
                "both draws of the pair must be served by the table once it has learnt them", table);
        require(summary.last_continued * 4u >= summary.last_frames * 2u * PairsPerFrame * 3u,
                "draws that change only GE_INDX_OFFSET and VGT_OBJECT_ID must stay clean and continue on the table",
                table);
        require(halfIs(table, 0, Half, FirstVertexStandard),
                "the table draw of the first variant reads the first vertex and the standard order from its draw words",
                table);
        require(halfIs(table, Half, Width, LastVertexReversedAlternate),
                "the table draw of the second variant reads the last vertex and the reversed alternate order from its "
                "draw words",
                table);
        require(table.color == control.color, "the table must draw the bytes of the normal path", table);
        std::cout << "table draws " << summary.table << ", normal draws " << summary.normal << '\n';
        if (std::getenv("APS5_REPLAY_KEEP_ARTIFACTS") == nullptr) {
            std::filesystem::remove_all(root);
        } else {
            std::cout << "table draw words replay files: " << root << '\n';
        }
        std::cout << "kyty_shim_table_draw_words: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
