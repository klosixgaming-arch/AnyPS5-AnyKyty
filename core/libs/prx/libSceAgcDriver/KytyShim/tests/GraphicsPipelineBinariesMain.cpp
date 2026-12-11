#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <regex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#endif

extern "C" int RunKytyGraphicsPipelineBinariesChild(const char* mode, const char* dir);

namespace {

namespace fs = std::filesystem;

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
constexpr std::uint64_t GuestBytes = 14 * Block;
constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 4;
constexpr std::uint32_t RecordBytes = 16;
constexpr std::uint32_t RecordCount = 4;
constexpr std::uint32_t Format32UInt = 20;
constexpr std::uint32_t SwizzleXyzw = 0xfac;
constexpr std::uint32_t EndProgram = 0xbf810000;

constexpr std::array<std::uint32_t, 16> VertexWords{
    0x7e000d05, 0x080200f4, 0x10020300, 0x100202f4, 0x060202f3, 0x060400f3, 0x10040500, 0x060404f3,
    0x7e060280, 0x7e0802f2, 0xf80008cf, 0x04030201, EndProgram, EndProgram, EndProgram, EndProgram,
};

constexpr std::array<std::uint32_t, 16> PixelWords{
    0x7e020290, 0xe0301000, 0x80000201, 0xbf8c0000, 0xf800180f, 0x02020202, EndProgram, EndProgram,
    EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram,
};

std::uint32_t low(std::uint64_t address) { return static_cast<std::uint32_t>(address >> 8u); }
std::uint32_t high(std::uint64_t address) { return static_cast<std::uint32_t>(address >> 40u); }
std::uint32_t bits(float value) { return std::bit_cast<std::uint32_t>(value); }

void append(std::vector<std::uint32_t>& words, std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    words.push_back(0xc0000000u | (static_cast<std::uint32_t>(payload.size() - 1) << 16u) | (opcode << 8u));
    words.insert(words.end(), payload);
}

std::vector<std::uint32_t> drawWords(bool strip, std::uint32_t target_mask) {
    std::vector<std::uint32_t> words;
    const std::pair<std::uint32_t, std::uint32_t> context[]{
        {0x2d5, 0x2000},
        {0x1b3, 0x2}, {0x1b4, 0x2}, {0x1b6, 0}, {0x207, 0}, {0x200, 0x72}, {0x203, 0},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240},
        {0x8e, target_mask}, {0x8f, 0xf}, {0x202, 0xcc0010},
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
    append(words, 0x79, {0x242, strip ? 6u : 4u});
    for (const auto& [offset, value] : context) append(words, 0x69, {offset, value});
    for (const auto& [offset, value] : shader) append(words, 0x76, {offset, value});
    for (std::uint32_t i = 0; i < user.size(); ++i) append(words, 0x76, {0x00c + i, user[i]});
    append(words, 0x2d, {3, 2});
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

void makeCapture(const fs::path& path, bool strip, std::uint32_t target_mask) {
    using AgcDriver::FrameCallKind;
    auto memory = std::vector<std::byte>(GuestBytes);
    const auto commands = drawWords(strip, target_mask);
    writeShader(memory, VertexHeader, VertexCode, 2, VertexWords);
    writeShader(memory, PixelHeader, PixelCode, 1, PixelWords);
    write(memory, Commands, std::span(commands));
    std::vector<std::uint32_t> depth((5 * Block) / sizeof(std::uint32_t), bits(0.75f));
    write(memory, Depth, std::span<const std::uint32_t>(depth));
    std::array<std::uint32_t, RecordCount * RecordBytes / sizeof(std::uint32_t)> records{};
    records[0] = bits(0.25f);
    records[RecordBytes / sizeof(std::uint32_t)] = bits(1.0f);
    write(memory, Records, std::span<const std::uint32_t>(records));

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
    emit({.kind = FrameCallKind::Flip, .accepted = 1, .cpuFlip = true, .values = {7, UINT64_MAX, 1, 0}});
    emit({.kind = FrameCallKind::End, .accepted = 2});
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\",\"arena_base\":65536,\"arena_bytes\":1082331693056,"
                  "\"start_boundary\":1,\"frames\":1,\"calls\":2,\"prologue_calls\":4,\"ranges\":1,"
                  "\"snapshot_bytes\":" + std::to_string(snapshot) +
                  ",\"unreadable_bytes\":0,\"host_only_sample_bytes\":0,\"warnings\":[]}\n");
}

std::string readFile(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::string quote(const fs::path& path) { return "\"" + path.string() + "\""; }

void setVariable(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

int runCmd(const std::string& cmd) {
#ifdef _WIN32
    return std::system(('"' + cmd + '"').c_str());
#else
    const int status = std::system(cmd.c_str());
    return status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

struct Replay {
    bool completed = false;
    std::string log;
    std::string frame;
};

Replay replay(const fs::path& tool, const fs::path& directory, const char* phase, bool strip, std::uint32_t target_mask,
              bool wait_manifest) {
    const auto run = directory / phase;
    fs::create_directories(directory / "app0" / "sce_sys");
    fs::create_directories(run);
    {
        std::ofstream param(directory / "app0" / "sce_sys" / "param.json", std::ios::binary | std::ios::trunc);
        param << "{\"titleId\":\"GPB000001\",\"appVersion\":\"01.00\"}\n";
        if (!param) throw std::runtime_error("could not write param.json");
    }
    makeCapture(run / "capture", strip, target_mask);
    const auto log = run / "replay.log";
    const auto frames = run / "frames";
    const auto command = quote(tool) + " " + quote(run / "capture") + " --strict --no-synthesize --repeat 1" +
                         (wait_manifest ? " --wait-manifest" : "") + " --frames " + quote(frames) + " > " + quote(log) +
                         " 2>&1";
    const auto previous = fs::current_path();
    fs::current_path(directory);
    std::fflush(nullptr);
    const int status = runCmd(command);
    fs::current_path(previous);
    Replay result;
    result.log = readFile(log);
    result.frame = readFile(frames / "replay-0.bmp");
    result.completed = status == 0 && !result.frame.empty();
    return result;
}

std::size_t countMatches(std::string_view text, std::string_view needle) {
    std::size_t n = 0;
    for (auto pos = text.find(needle); pos != std::string_view::npos; pos = text.find(needle, pos + needle.size())) ++n;
    return n;
}

}

int main(int argc, char** argv) {
    try {
        if (argc >= 4 && std::string_view(argv[1]) == "--child") {
            return RunKytyGraphicsPipelineBinariesChild(argv[2], argv[3]);
        }
        if (argc != 2) {
            throw std::runtime_error("usage: kyty_shim_graphics_pipeline_binaries_tests <agc_frame_replay>");
        }
        const auto self = fs::absolute(argv[0]);
        const auto tool = fs::absolute(argv[1]);
        const auto root = fs::temp_directory_path() /
                          ("kyty-gpb-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);

        setVariable("ANYPS5_NO_SHADER_CACHE", "0");
        const auto sub_dir = root / "sub";
        fs::create_directories(sub_dir);
        const int seed_rc = runCmd(quote(self) + " --child seed " + quote(sub_dir));
        if (seed_rc == 77) {
            std::cout << "kyty_shim_graphics_pipeline_binaries: skipped (no suitable Vulkan device)\n";
            fs::remove_all(root);
            return 77;
        }
        if (seed_rc != 0) throw std::runtime_error("child seed failed");
        const int restore_rc = runCmd(quote(self) + " --child restore " + quote(sub_dir));

        const auto driver_cache = root / "driver-cache";
        fs::create_directories(driver_cache);
        setVariable("__GL_SHADER_DISK_CACHE_PATH", driver_cache.string().c_str());
        setVariable("MESA_SHADER_CACHE_DIR", driver_cache.string().c_str());
        setVariable("KYTY_PIPELINE_MANIFEST", "1");
        setVariable("KYTY_RECORD_PIPELINE_MANIFEST", "0");
        setVariable("KYTY_PIPELINE_LIBRARIES", "1");
        setVariable("KYTY_ASYNC_PIPELINES", "0");
        setVariable("KYTY_GPU_PIPELINE", "0");
        setVariable("KYTY_PIPELINE_STALL_LOG_MS", "0");
        setVariable("KYTY_PIPELINE_COMPILE_AUDIT", "1");

        const auto run_dir = root / "replay";
        const auto seed = replay(tool, run_dir, "seed", false, 0xf, true);
        if (!seed.completed) {
            std::cerr << seed.log << '\n';
            throw std::runtime_error("agc_frame_replay seed failed");
        }

        const auto bin_dir = run_dir / "_PipelineCache" / "GPB000001_01.00.compute-v1";
        std::vector<fs::path> seed_bins;
        if (fs::exists(bin_dir)) {
            for (const auto& e: fs::directory_iterator(bin_dir)) {
                if (e.path().extension() == ".bin") seed_bins.push_back(e.path().filename());
            }
        }

        const auto link = replay(tool, run_dir, "link", true, 0x1, true);
        if (!link.completed) {
            std::cerr << link.log << '\n';
            throw std::runtime_error("agc_frame_replay link failed");
        }

        const std::regex whole_re(R"(\[kyty-pipeline-compile\] kind=graphics [^\n]*file=(\S+\.bin))");
        for (std::sregex_iterator it(link.log.begin(), link.log.end(), whole_re), end; it != end; ++it) {
            const auto name = fs::path((*it)[1].str());
            if (std::find(seed_bins.begin(), seed_bins.end(), name) == seed_bins.end()) {
                fs::remove(bin_dir / name);
            }
        }

        setVariable("KYTY_RECORD_PIPELINE_MANIFEST", "0");
        const auto warm = replay(tool, run_dir, "warm", true, 0x1, true);
        if (!warm.completed || warm.frame != link.frame) {
            std::cerr << warm.log << '\n';
            throw std::runtime_error("agc_frame_replay warm failed");
        }

        const auto warm_whole_compiles = countMatches(warm.log, "[kyty-pipeline-compile] kind=graphics ");
        const auto warm_gpl_compiles   = countMatches(warm.log, "[kyty-pipeline-compile] kind=graphics_library ");
        if (restore_rc != 0 || warm_whole_compiles != 0 || warm_gpl_compiles != 0) {
            std::cerr << warm.log << '\n';
            std::cerr << "restore_rc=" << restore_rc << " warm whole compiles=" << warm_whole_compiles
                      << " warm library compiles=" << warm_gpl_compiles << '\n';
            throw std::runtime_error("graphics pipeline binaries restore or warm replay failed");
        }

        fs::remove_all(root);
        std::cout << "kyty_shim_graphics_pipeline_binaries: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
