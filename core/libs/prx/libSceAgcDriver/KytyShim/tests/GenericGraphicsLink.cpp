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
constexpr std::uint64_t GuestBytes = 14 * Block;
constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 4;
constexpr std::uint32_t RecordBytes = 16;
constexpr std::uint32_t RecordCount = 4;
constexpr std::uint32_t Format32UInt = 20;
constexpr std::uint32_t SwizzleXyzw = 0xfac;
constexpr std::uint32_t EndProgram = 0xbf810000;
constexpr std::string_view BuildLine = "[kyty-variant] build stage=";
constexpr std::string_view PipelineLine = "[kyty-startup] runtime_pipeline";
constexpr std::string_view LinkedRoute = "route=linked fs=ready pr=ready";
constexpr std::string_view FirstDraw = "[kyty-startup] first_draw";
constexpr std::string_view StartupDone = "Pipeline manifest: startup modules";

constexpr std::array<std::uint32_t, 16> VertexWords{
    0x7e000d05, 0x080200f4, 0x10020300, 0x100202f4, 0x060202f3, 0x060400f3, 0x10040500, 0x060404f3,
    0x7e060280, 0x7e0802f2, 0xf80008cf, 0x04030201, EndProgram, EndProgram, EndProgram, EndProgram,
};

constexpr std::array<std::uint32_t, 16> PixelWords{
    0x7e020290, 0xe0301000, 0x80000201, 0xbf8c0000, 0xf800180f, 0x02020202, EndProgram, EndProgram,
    EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram,
};

struct DrawState {
    bool strip = false;
    std::uint32_t target_mask = 0xf;
    bool rect = false;
};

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

std::vector<std::uint32_t> drawWords(const DrawState& state) {
    std::vector<std::uint32_t> words;
    const std::pair<std::uint32_t, std::uint32_t> context[]{
        {0x2d5, 0x2000},
        {0x1b3, 0x2}, {0x1b4, 0x2}, {0x1b6, 0}, {0x207, 0}, {0x200, 0x72}, {0x203, 0},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240},
        {0x8e, state.target_mask}, {0x8f, 0xf}, {0x202, 0xcc0010},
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
    append(words, 0x79, {0x242, state.rect ? 0x11u : state.strip ? 6u : 4u});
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

void makeCapture(const std::filesystem::path& path, const DrawState& state) {
    using AgcDriver::FrameCallKind;
    auto memory = std::vector<std::byte>(GuestBytes);
    const auto commands = drawWords(state);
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

Replay replay(const std::filesystem::path& tool, const std::filesystem::path& root, const char* scenario,
              const char* phase, const DrawState& state, bool wait_manifest) {
    const auto directory = root / scenario;
    const auto run = directory / phase;
    std::filesystem::create_directories(directory / "app0" / "sce_sys");
    std::filesystem::create_directories(run);
    {
        std::ofstream param(directory / "app0" / "sce_sys" / "param.json", std::ios::binary | std::ios::trunc);
        param << "{\"titleId\":\"GLNK00001\",\"appVersion\":\"01.00\"}\n";
        if (!param) throw std::runtime_error("could not write synthetic title metadata");
    }
    makeCapture(run / "capture", state);
    const auto log = run / "replay.log";
    const auto frames = run / "frames";
    const auto command = quote(tool) + " " + quote(run / "capture") + " --strict --no-synthesize --repeat 1" +
                         (wait_manifest ? " --wait-manifest" : "") + " --frames " + quote(frames) + " > " + quote(log) +
                         " 2>&1";
    const auto previous = std::filesystem::current_path();
    std::filesystem::current_path(directory);
    std::fflush(nullptr);
#ifdef _WIN32
    const int status = std::system(('"' + command + '"').c_str());
#else
    const int status = std::system(command.c_str());
#endif
    std::filesystem::current_path(previous);
    Replay result;
    result.log = readFile(log);
    result.frame = readFile(frames / "replay-0.bmp");
    result.completed = status == 0 && !result.frame.empty();
    return result;
}

void printTail(const std::string& log) {
    constexpr std::size_t TailBytes = 4000;
    std::cerr << (log.size() > TailBytes ? log.substr(log.size() - TailBytes) : log) << '\n';
}

std::size_t count(std::string_view text, std::string_view needle) {
    std::size_t found = 0;
    for (auto at = text.find(needle); at != std::string_view::npos; at = text.find(needle, at + needle.size())) ++found;
    return found;
}

std::size_t dropPipelines(const std::filesystem::path& manifest) {
    std::istringstream lines(readFile(manifest));
    std::string        kept;
    std::size_t        dropped = 0;
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind("P ", 0) == 0) {
            ++dropped;
            continue;
        }
        kept += line + "\n";
    }
    if (kept.find("\nM ") == std::string::npos) return 0;
    std::ofstream(manifest, std::ios::binary | std::ios::trunc) << kept;
    return dropped;
}

std::vector<double> lastNumbers(const std::string& log, const std::regex& line) {
    std::vector<double> numbers;
    for (auto match = std::sregex_iterator(log.begin(), log.end(), line); match != std::sregex_iterator(); ++match) {
        numbers.clear();
        for (std::size_t group = 1; group < match->size(); ++group) numbers.push_back(std::stod((*match)[group].str()));
    }
    return numbers;
}

const std::regex RecordedStats(R"(recorded libraries: fs (\d+) pr (\d+) from the driver cache \(([0-9.]+) ms avg\); compiled fs (\d+) \(([0-9.]+) ms avg\) pr (\d+) \(([0-9.]+) ms avg\))");
const std::regex DrawCacheStats(R"(from the driver cache at a draw (\d+))");
const std::regex StageStats(R"(stage libraries requested: fs (\d+) pr (\d+))");
const std::regex OnDiskStats(R"(stage libraries requested: fs (\d+) pr (\d+); on disk, created at their first use: fs (\d+) pr (\d+))");
constexpr std::string_view LibraryCreation = "[kyty-driver-pipeline] kind=graphics";
constexpr std::string_view ReleasedAtStartup = " pipelines found in the cache and released until their first use";
constexpr std::string_view LibraryCompile = "[kyty-pipeline-compile] kind=graphics_library ";
constexpr std::string_view WholeCompile = "[kyty-pipeline-compile] kind=graphics ";

std::size_t compiledLibraries(std::string_view log) {
    std::size_t found = 0;
    for (auto at = log.find(LibraryCreation); at != std::string_view::npos; at = log.find(LibraryCreation, at + 1)) {
        const auto line = log.substr(at, log.find('\n', at) - at);
        const bool link = line.find("kind=graphics_link ") != std::string_view::npos;
        found += !link && line.find(" event=no_compile ") == std::string_view::npos ? 1u : 0u;
    }
    return found;
}

std::size_t keepRectListRequests(const std::filesystem::path& manifest, bool requests) {
    std::istringstream lines(readFile(manifest));
    std::string        kept;
    std::size_t        rect = 0;
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind("P ", 0) != 0) {
            kept += line + "\n";
            continue;
        }
        if (line.find(" pcp=3") == std::string::npos) continue;
        ++rect;
        if (requests) kept += line + " prlib\n";
    }
    std::ofstream(manifest, std::ios::binary | std::ios::trunc) << kept;
    return rect;
}

void dropRecordedPipelines(const std::filesystem::path& manifest) {
    std::istringstream lines(readFile(manifest));
    std::string        kept;
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind("P ", 0) != 0) kept += line + "\n";
    }
    std::ofstream(manifest, std::ios::binary | std::ios::trunc) << kept;
}

void appendSessionAfterFirstMinute(const std::filesystem::path& use) {
    std::istringstream lines(readFile(use));
    std::string        session = "S\nT\nW\n";
    for (std::string line; std::getline(lines, line);) {
        if (line.size() == 16 && line.find_first_not_of("0123456789abcdef") == std::string::npos) session += line + "\n";
    }
    std::ofstream(use, std::ios::binary | std::ios::app) << session;
}

const std::regex BuiltStats(R"(libraries built vi (\d+) \(([0-9.]+) ms avg\) fo (\d+) \(([0-9.]+) ms avg\) pr (\d+) \(([0-9.]+) ms avg\) fs (\d+) \(([0-9.]+) ms avg\); linked (\d+) \(([0-9.]+) ms avg\))");

}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: kyty_shim_generic_graphics_link_tests <agc_frame_replay>");
        const auto tool = std::filesystem::absolute(argv[1]);
        const auto root = std::filesystem::temp_directory_path() /
                          ("kyty-generic-graphics-link-" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        const auto driver_cache = [&](const char* name) {
            const auto directory = root / name;
            std::filesystem::create_directories(directory);
            setVariable("__GL_SHADER_DISK_CACHE_PATH", directory.string().c_str());
            setVariable("MESA_SHADER_CACHE_DIR", directory.string().c_str());
        };
        setVariable("KYTY_PIPELINE_MANIFEST", "1");
        setVariable("KYTY_RECORD_PIPELINE_MANIFEST", "1");
        setVariable("KYTY_SHADER_VARIANT_LOG", "1");
        setVariable("KYTY_ASYNC_PIPELINES", "0");
        setVariable("KYTY_GPU_PIPELINE", "0");
        setVariable("KYTY_PIPELINE_STALL_LOG_MS", "0");
        setVariable("ANYPS5_NO_SHADER_CACHE", "1");
        const auto require = [&](bool condition, const char* message, const Replay& result) {
            if (condition) return;
            std::cerr << "generic graphics link replay files: " << root << '\n';
            printTail(result.log);
            throw std::runtime_error(message);
        };

        const DrawState recorded{};
        const DrawState other{.strip = true, .target_mask = 0x1};
        driver_cache("seed-driver-cache");
        const auto seed = replay(tool, root, "link", "seed", recorded, false);
        if (!seed.completed) {
            const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
            std::cerr << "the seed replay did not complete" << (required ? "" : "; skipping (no usable Vulkan device?)") << '\n';
            printTail(seed.log);
            return required ? 1 : 77;
        }
        const auto manifest = root / "link" / "_PipelineCache" / "GLNK00001_01.00.kpm";
        require(std::filesystem::is_regular_file(manifest) && std::filesystem::file_size(manifest) > 0,
                "the seed did not save a manifest", seed);
        if (seed.log.find("graphics pipeline libraries on") == std::string::npos) {
            std::cerr << "graphics pipeline libraries are off on this device; skipping\n";
            return 77;
        }

        const auto control = replay(tool, root, "control", "run", other, false);
        require(control.completed && control.frame != seed.frame,
                "the control replay of the other render state must draw a different frame", control);

        driver_cache("driver-cache");
        const auto linked = replay(tool, root, "link", "other-state", other, true);
        require(linked.completed && linked.frame == control.frame,
                "the generic pipeline linked for a new render state must draw the control frame", linked);
        const auto linked_start = linked.log.find(StartupDone);
        require(linked_start != std::string::npos && linked.log.find(FirstDraw, linked_start) != std::string::npos,
                "the replay must finish its startup before the first draw", linked);
        const std::string_view after = std::string_view(linked.log).substr(linked_start);
        require(after.find(BuildLine) == std::string_view::npos,
                "a new vertex input and fragment output state must not translate a stage", linked);
        require(count(after, PipelineLine) == 1 && count(after, LinkedRoute) == 1,
                "a new vertex input and fragment output state must be served by one link of ready libraries", linked);
        const auto built = lastNumbers(linked.log, BuiltStats);
        const auto recorded_stats = lastNumbers(linked.log, RecordedStats);
        require(built.size() == 10 && built[0] == 1 && built[2] == 1 && built[8] == 1,
                "the draw must build a new vertex input and a new fragment output library and link once", linked);
        require(built[4] == 0 && built[6] == 0,
                "the draw must not compile a pre-rasterization or fragment shader library", linked);
        require(recorded_stats.size() == 7 && recorded_stats[0] + recorded_stats[3] >= 1 &&
                    recorded_stats[1] + recorded_stats[5] >= 1,
                "the startup must build the fragment shader and pre-rasterization libraries of the recorded pipeline",
                linked);

        const auto warm = replay(tool, root, "link", "warm", other, true);
        const auto warm_start = warm.log.find(StartupDone);
        require(warm.completed && warm.frame == control.frame && warm_start != std::string::npos &&
                    warm.log.find(PipelineLine, warm_start) == std::string::npos,
                "the linked state recorded in the manifest must draw without creating a pipeline", warm);
        const auto warm_stats = lastNumbers(warm.log, RecordedStats);
        require(warm_stats.size() == 7, "the second startup must report its recorded libraries", warm);
        if (warm_stats[0] + warm_stats[1] == 0) {
            std::cout << "the driver served no library from its disk cache; the second startup check is skipped\n";
        } else {
            require(warm_stats[0] >= 1 && warm_stats[1] >= 1 && warm_stats[3] == 0 && warm_stats[5] == 0,
                    "a second startup must take the recorded libraries from the driver cache without compiling", warm);
        }

        driver_cache("stage-seed-driver-cache");
        const auto stage_seed = replay(tool, root, "stage", "seed", recorded, false);
        require(stage_seed.completed, "the seed of the unrecorded pair must draw", stage_seed);
        const auto stage_manifest = root / "stage" / "_PipelineCache" / "GLNK00001_01.00.kpm";
        require(dropPipelines(stage_manifest) != 0, "the seed must record its modules and at least one pipeline",
                stage_seed);
        driver_cache("stage-driver-cache");
        const auto unrecorded = replay(tool, root, "stage", "unrecorded", other, true);
        const auto unrecorded_start = unrecorded.log.find(StartupDone);
        require(unrecorded.completed && unrecorded.frame == control.frame && unrecorded_start != std::string::npos,
                "a pair of generic modules without any recorded pipeline must draw the control frame", unrecorded);
        const std::string_view unrecorded_after = std::string_view(unrecorded.log).substr(unrecorded_start);
        const auto stage_built = lastNumbers(unrecorded.log, BuiltStats);
        const auto stage_requested = lastNumbers(unrecorded.log, StageStats);
        require(stage_requested.size() == 2 && stage_requested[0] >= 1 && stage_requested[1] >= 1,
                "the startup must prepare a fragment shader and a pre-rasterization library per generic stage", unrecorded);
        const auto stage_recorded = lastNumbers(unrecorded.log, RecordedStats);
        const auto stage_draw     = lastNumbers(unrecorded.log, DrawCacheStats);
        require(stage_recorded.size() == 7 && stage_recorded[0] + stage_recorded[3] >= 1 &&
                    stage_recorded[1] + stage_recorded[5] >= 1 && stage_draw.size() == 1 && stage_draw[0] == 0,
                "the startup must build both libraries of the pair, and the draw must not take one from the driver cache",
                unrecorded);
        require(unrecorded_after.find(BuildLine) == std::string_view::npos && count(unrecorded_after, LinkedRoute) == 1 &&
                    stage_built.size() == 10 && stage_built[4] == 0 && stage_built[6] == 0,
                "a pair never recorded together must be served by a link of the libraries prepared per stage", unrecorded);

        driver_cache("precook-seed-driver-cache");
        const auto precook_seed = replay(tool, root, "precook", "seed", recorded, false);
        require(precook_seed.completed, "the seed of the precooked title must draw", precook_seed);
        const auto precook_manifest = root / "precook" / "_PipelineCache" / "GLNK00001_01.00.kpm";
        const auto precook_driver   = root / "precook" / "_PipelineCache" / "GLNK00001.bin";
        require(dropPipelines(precook_manifest) != 0, "the seed must record its modules and at least one pipeline",
                precook_seed);
        std::filesystem::remove(precook_driver);
        driver_cache("precook-driver-cache");
        const auto precook = replay(tool, root, "precook", "precook", other, true);
        require(dropPipelines(precook_manifest) != 0, "the precook draw must record its pipeline", precook);
        const auto precook_recorded = lastNumbers(precook.log, RecordedStats);
        const auto precook_requested = lastNumbers(precook.log, StageStats);
        require(precook.completed && precook_requested.size() == 2 && precook_requested[0] >= 1 &&
                    precook_requested[1] >= 1 && precook_recorded.size() == 7 &&
                    precook_recorded[0] + precook_recorded[3] >= 1 && precook_recorded[1] + precook_recorded[5] >= 1,
                "the precook startup must build a fragment shader and a pre-rasterization library per stage", precook);
        const auto first = replay(tool, root, "precook", "first-launch", recorded, true);
        const auto first_start = first.log.find(StartupDone);
        require(first.completed && first.frame == precook_seed.frame && first_start != std::string::npos &&
                    first.log.find(FirstDraw, first_start) != std::string::npos,
                "the first launch after the precook must finish its startup and draw the seed frame", first);
        const std::string_view first_after = std::string_view(first.log).substr(first_start);
        const auto first_recorded = lastNumbers(first.log, RecordedStats);
        const auto first_built = lastNumbers(first.log, BuiltStats);
        const auto first_draw = lastNumbers(first.log, DrawCacheStats);
        require(first_recorded.size() == 7 && first_recorded[0] >= 1 && first_recorded[1] >= 1 &&
                    first_recorded[3] == 0 && first_recorded[5] == 0,
                "the first launch must take the precooked stage libraries from the driver cache without compiling",
                first);
        require(first.log.find("[kyty-defect] graphics-compile") == std::string::npos &&
                    first_after.find(BuildLine) == std::string_view::npos && count(first_after, LinkedRoute) == 1 &&
                    first_built.size() == 10 && first_built[4] == 0 && first_built[6] == 0 && first_draw.size() == 1 &&
                    first_draw[0] == 0,
                "the first draw must link the precooked libraries without compiling one", first);

        const DrawState rect{.rect = true};
        const auto rect_first_launch = [&](const char* scenario, bool requests) {
            driver_cache((std::string(scenario) + "-seed-driver-cache").c_str());
            const auto rect_seed = replay(tool, root, scenario, "seed", rect, false);
            require(rect_seed.completed, "the seed of the rect-list draw must draw", rect_seed);
            const auto rect_manifest = root / scenario / "_PipelineCache" / "GLNK00001_01.00.kpm";
            require(keepRectListRequests(rect_manifest, requests) != 0,
                    "the seed must record its rect-list pipeline", rect_seed);
            const auto shipped = readFile(rect_manifest);
            std::filesystem::remove(root / scenario / "_PipelineCache" / "GLNK00001.bin");
            driver_cache((std::string(scenario) + "-driver-cache").c_str());
            const auto rect_precook = replay(tool, root, scenario, "precook", recorded, true);
            require(rect_precook.completed, "the precook of the rect-list title must draw", rect_precook);
            std::ofstream(rect_manifest, std::ios::binary | std::ios::trunc) << shipped;
            auto launch = replay(tool, root, scenario, "first-launch", rect, true);
            const auto start = launch.log.find(StartupDone);
            require(launch.completed && launch.frame == rect_seed.frame && start != std::string::npos &&
                        launch.log.find(FirstDraw, start) != std::string::npos,
                    "the first rect-list launch must finish its startup and draw the seed frame", launch);
            return launch;
        };
        const auto rect_launch = rect_first_launch("rect", true);
        const auto rect_start = rect_launch.log.find(StartupDone);
        const std::string_view rect_after = std::string_view(rect_launch.log).substr(rect_start);
        const auto rect_recorded = lastNumbers(rect_launch.log, RecordedStats);
        const auto rect_built = lastNumbers(rect_launch.log, BuiltStats);
        require(rect_recorded.size() == 7 && rect_recorded[1] >= 2 && rect_recorded[3] == 0 && rect_recorded[5] == 0,
                "the first launch must take the precooked rect-list pre-rasterization library from the driver cache",
                rect_launch);
        require(rect_launch.log.find("[kyty-defect] graphics-compile") == std::string::npos &&
                    rect_after.find(BuildLine) == std::string_view::npos && count(rect_after, LinkedRoute) == 1 &&
                    rect_built.size() == 10 && rect_built[4] == 0 && rect_built[6] == 0,
                "the first rect-list draw must link the precooked libraries without compiling one", rect_launch);
        const auto bare_launch = rect_first_launch("rect-bare", false);
        const auto bare_built  = lastNumbers(bare_launch.log, BuiltStats);
        require(bare_built.size() == 10 && bare_built[4] >= 1,
                "without its request the rect-list pre-rasterization library must be compiled at the draw", bare_launch);

        driver_cache("lazy-seed-driver-cache");
        const auto lazy_seed = replay(tool, root, "lazy", "seed", recorded, false);
        require(lazy_seed.completed, "the seed of the lazy restore must draw", lazy_seed);
        dropRecordedPipelines(root / "lazy" / "_PipelineCache" / "GLNK00001_01.00.kpm");
        std::filesystem::remove(root / "lazy" / "_PipelineCache" / "GLNK00001.bin");
        setVariable("KYTY_RECORD_PIPELINE_MANIFEST", "0");
        setVariable("ANYPS5_NO_SHADER_CACHE", "0");
        driver_cache("lazy-driver-cache");
        const auto lazy_store = replay(tool, root, "lazy", "store", other, true);
        require(lazy_store.completed && lazy_store.frame == control.frame,
                "the replay that stores the stage library binaries must draw the control frame", lazy_store);
        if (lazy_store.log.find("Vulkan pipeline binaries: ") == std::string::npos) {
            std::cout << "pipeline binaries are off on this device; the lazy restore check is skipped\n";
        } else {
            appendSessionAfterFirstMinute(root / "lazy" / "_PipelineCache" / "GLNK00001_01.00.use");
            setVariable("KYTY_PIPELINE_COMPILE_AUDIT", "1");
            const auto lazy = replay(tool, root, "lazy", "restore", other, true);
            const auto lazy_start = lazy.log.find(StartupDone);
            require(lazy.completed && lazy.frame == control.frame && lazy_start != std::string::npos,
                    "stage libraries created at their first use must draw the control frame", lazy);
            const auto on_disk = lastNumbers(lazy.log, OnDiskStats);
            require(on_disk.size() == 4 && on_disk[2] >= 1 && on_disk[3] >= 1,
                    "the startup must find the fragment shader and pre-rasterization binaries on disk", lazy);
            const std::string_view before = std::string_view(lazy.log).substr(0, lazy_start);
            const std::string_view lazy_after = std::string_view(lazy.log).substr(lazy_start);
            const auto released_at = lazy.log.find(ReleasedAtStartup);
            const auto released_start = released_at == std::string::npos ? released_at : lazy.log.rfind(": ", released_at);
            require(count(before, LibraryCreation) == 0 && count(before, LibraryCompile) == 0 &&
                        count(before, WholeCompile) == 0 && released_start != std::string::npos &&
                        std::strtol(lazy.log.c_str() + released_start + 2, nullptr, 10) >= 1,
                    "pipelines and stage libraries found on disk must not be created at startup", lazy);
            const auto lazy_built = lastNumbers(lazy.log, BuiltStats);
            require(count(lazy_after, LibraryCreation) >= 1 && compiledLibraries(lazy.log) == 0 &&
                        count(lazy.log, LibraryCompile) == 0 && count(lazy.log, WholeCompile) == 0 &&
                        lazy_after.find(BuildLine) == std::string_view::npos &&
                        lazy_built.size() == 10 && lazy_built[4] == 0 && lazy_built[6] == 0,
                    "the first draw must create its pipeline from binaries without a compilation", lazy);
            std::cout << "lazy restore: fs " << on_disk[2] << " pr " << on_disk[3]
                      << " stage libraries left on disk at startup, " << count(lazy_after, LibraryCreation)
                      << " pipelines created from their binaries at the first draw\n";
        }

        std::cout << "first startup: fs " << recorded_stats[3] << " compiled (" << recorded_stats[4] << " ms avg), pr "
                  << recorded_stats[5] << " compiled (" << recorded_stats[6] << " ms avg); new state: vi " << built[0]
                  << " (" << built[1] << " ms avg), fo " << built[2] << " (" << built[3] << " ms avg), linked "
                  << built[8] << " (" << built[9] << " ms avg); second startup: fs " << warm_stats[0] << " pr "
                  << warm_stats[1] << " from the driver cache (" << warm_stats[2] << " ms avg); first launch after the "
                  << "precook: fs " << first_recorded[0] << " pr " << first_recorded[1] << " from the driver cache, "
                  << "nothing compiled; first rect-list launch: pr " << rect_recorded[1]
                  << " from the driver cache, nothing compiled (" << bare_built[4]
                  << " pr compiled at the draw without the request)\n";
        if (std::getenv("APS5_REPLAY_KEEP_ARTIFACTS") == nullptr) {
            std::filesystem::remove_all(root);
        } else {
            std::cout << "generic graphics link replay files: " << root << '\n';
        }
        std::cout << "kyty_shim_generic_graphics_link: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
