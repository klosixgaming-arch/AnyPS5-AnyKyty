#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"

#include <algorithm>
#include <array>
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
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::uint64_t GuestBase = 0x200800000;
constexpr std::uint64_t Block = 0x10000;
constexpr std::uint64_t Header = GuestBase + 0x100;
constexpr std::uint64_t Code = GuestBase + 0x800;
constexpr std::uint64_t Commands = GuestBase + 0x8000;
constexpr std::uint64_t Tables = GuestBase + 0x9000;
constexpr std::uint64_t Textures = GuestBase + Block;
constexpr std::uint64_t Output = GuestBase + 2 * Block;
constexpr std::uint64_t GuestBytes = 3 * Block;
constexpr std::uint32_t Lanes = 64;
constexpr std::uint32_t RowBytes = Lanes * 16u;
constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Format8888 = 56;
constexpr std::uint32_t Format32UInt = 20;
constexpr std::uint32_t Fill = 0xdeadbeefu;
constexpr std::string_view BuildLine = "[kyty-variant] build stage=CS";
constexpr std::string_view ServeLine = "[kyty-variant] serve stage=CS";
constexpr std::string_view WidenLine = "[kyty-variant] widen stage=CS";
constexpr std::string_view ReadyLine = "[kyty-variant] ready-pipeline stage=CS module=";
constexpr std::string_view UnservedLine = "[kyty-gpl] unserved compute 0x";

constexpr std::array<std::uint32_t, 31> LoopWords{
    0xf4080600, 0xfa000100, 0x7e080d00, 0x060808f0, 0x100808ff, 0x3c800000, 0x7e0a02f0, 0x340c0084,
    0x7e100280, 0x7e120280, 0x7e140280, 0x7e160280, 0xbe830380, 0xbf0a0203, 0xbf84000d, 0x8f248503,
    0xf40c0200, 0x48000000, 0xbf8cc07f, 0xf09c0f08, 0x00c20004, 0xbf8c3f70, 0x3a100108, 0x3a120309,
    0x3a14050a, 0x3a16070b, 0x80038103, 0xbf82fff1, 0xe0781000, 0x80010806, 0xbf810000,
};

constexpr std::array<std::uint32_t, 7> FormattedWords{
    0x34020082u, 0xe0001000u, 0x80000201u, 0xbf8c0000u, 0xe0701000u, 0x80010201u, 0xbf810000u,
};

enum Texture : std::uint32_t { FloatA, FloatB, UintC };

struct Dispatch {
    std::array<Texture, 3> table;
    std::uint32_t count;
    std::uint32_t stride = 0;
    std::uint32_t bounds = 3;
};

constexpr std::array<Dispatch, 7> Dispatches{{
    {{FloatA, FloatB, FloatA}, 2u},
    {{FloatA, FloatA, FloatA}, 1u},
    {{FloatB, FloatA, FloatA}, 3u},
    {{FloatA, UintC, FloatA}, 2u},
    {{FloatB, FloatB, FloatB}, 3u},
    {{FloatB, UintC, FloatA}, 3u},
    {{FloatA, FloatB, FloatA}, 2u},
}};

constexpr std::array<Dispatch, 2> PreparedDispatches{{
    {{FloatA, FloatB, FloatA}, 2u},
    {{FloatA, UintC, FloatA}, 2u},
}};

constexpr std::uint32_t Rows = 32;
static_assert(Dispatches.size() * RowBytes <= Rows * Width * 4u);

std::uint64_t textureAddress(Texture texture) {
    return Textures + texture * 0x100u;
}

std::array<std::uint32_t, 8> tsharp(Texture texture) {
    const auto base = textureAddress(texture) >> 8u;
    const auto format = texture == UintC ? Format32UInt : Format8888;
    return {static_cast<std::uint32_t>(base),
            static_cast<std::uint32_t>((base >> 32u) & 0xffu) | (format << 20u) | (3u << 30u),
            15u, 0xfacu | (9u << 28u), 0u, 0u, 0u, 0u};
}

std::array<std::uint32_t, 4> output(std::uint32_t row, const Dispatch& dispatch) {
    const auto address = Output + row * RowBytes;
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (dispatch.stride << 16u),
            dispatch.stride ? RowBytes / dispatch.stride : RowBytes,
            0xfacu | (Format32UInt << 12u) | (1u << 24u) | (dispatch.bounds << 28u)};
}

void append(std::vector<std::uint32_t>& words, std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    words.push_back(0xc0000000u | (static_cast<std::uint32_t>(payload.size() - 1) << 16u) | (opcode << 8u));
    words.insert(words.end(), payload);
}

std::vector<std::uint32_t> dispatchWords(std::span<const Dispatch> dispatches, int buffer_format) {
    std::vector<std::uint32_t> words;
    for (std::uint32_t row = 0; row < dispatches.size(); ++row) {
        const auto table = Tables + row * 0x200u;
        const auto target = output(row, dispatches[row]);
        append(words, 0x76, {0x20c, static_cast<std::uint32_t>(Code >> 8u), static_cast<std::uint32_t>(Code >> 40u)});
        append(words, 0x76, {0x212, 0u});
        append(words, 0x76, {0x213, 8u << 1u});
        append(words, 0x76, {0x207, Lanes, 1u, 1u});
        std::array<std::uint32_t, 4> source{
            static_cast<std::uint32_t>(table), static_cast<std::uint32_t>(table >> 32u), dispatches[row].count, 0u};
        if (buffer_format >= 0) {
            const auto address = textureAddress(FloatA);
            source = buffer_format == 0 ? std::array<std::uint32_t, 4>{} :
                std::array<std::uint32_t, 4>{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u),
                    Lanes * 4u, 0xfacu | (static_cast<std::uint32_t>(buffer_format) << 12u) | (1u << 24u) | (3u << 28u)};
        }
        append(words, 0x76, {0x240, source[0], source[1], source[2], source[3], target[0], target[1], target[2], target[3]});
        append(words, 0x15, {1u, 1u, 1u, 0x41u});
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

void writeShader(std::span<std::byte> memory, std::span<const std::uint32_t> code) {
    struct ShaderHeader {
        Shader shader{};
        ShaderUserData user{};
    };
    ShaderHeader header{};
    header.shader.file_header = 0x34333231;
    header.shader.version = 0x18;
    header.shader.header_size = sizeof(ShaderHeader);
    header.shader.shader_size = static_cast<std::uint32_t>(code.size_bytes());
    header.shader.code = reinterpret_cast<const void*>(Code);
    header.shader.type = 0;
    header.shader.user_data = reinterpret_cast<ShaderUserData*>(Header + offsetof(ShaderHeader, user));
    write(memory, Header, std::span<const ShaderHeader>(&header, 1));
    write(memory, Code, code);
}

void makeCapture(const std::filesystem::path& path, std::span<const Dispatch> dispatches, int buffer_format = -1) {
    using AgcDriver::FrameCallKind;
    auto memory = std::vector<std::byte>(GuestBytes);
    const auto commands = dispatchWords(dispatches, buffer_format);
    writeShader(memory, buffer_format < 0 ? std::span<const std::uint32_t>(LoopWords) : std::span<const std::uint32_t>(FormattedWords));
    write(memory, Commands, std::span(commands));
    for (std::uint32_t row = 0; row < dispatches.size(); ++row) {
        const std::array<std::uint32_t, 4> sampler{0x12u, 0u, 0u, 0u};
        const auto table = Tables + row * 0x200u;
        for (std::uint32_t entry = 0; entry < dispatches[row].table.size(); ++entry) {
            const auto descriptor = tsharp(dispatches[row].table[entry]);
            write(memory, table + entry * 0x20u, std::span<const std::uint32_t>(descriptor));
        }
        write(memory, table + 0x100u, std::span<const std::uint32_t>(sampler));
    }
    for (std::uint32_t texture = 0; texture < 3u; ++texture) {
        std::vector<std::uint32_t> texels(Lanes);
        for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
            texels[lane] = (0x9e3779b9u * (lane + 1u + texture * 97u)) ^ (0x01234567u << texture);
        }
        write(memory, textureAddress(static_cast<Texture>(texture)), std::span<const std::uint32_t>(texels));
    }
    std::vector<std::uint32_t> filled(Width * Rows, Fill);
    write(memory, Output, std::span<const std::uint32_t>(filled));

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
    emit({.kind = FrameCallKind::RegisterShader, .address = Header});
    emit({.kind = FrameCallKind::RegisterVideoOutput, .values = {7}});
    emit({.kind = FrameCallKind::DisplayBuffer, .address = Output,
          .values = {0, 0x8000000022000000ull, Width, Rows, 0, 0, 0, 0, 0}});
    emit({.kind = FrameCallKind::FrameStart, .values = {1}});
    emit({.kind = FrameCallKind::Submit, .address = Commands, .size = commands.size()});
    emit({.kind = FrameCallKind::Flip, .accepted = 1, .cpuFlip = true, .values = {7, UINT64_MAX, 1, 0}});
    emit({.kind = FrameCallKind::End, .accepted = 2});
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\",\"arena_base\":65536,\"arena_bytes\":1082331693056,"
                  "\"start_boundary\":1,\"frames\":1,\"calls\":2,\"prologue_calls\":3,\"ranges\":1,"
                  "\"snapshot_bytes\":" + std::to_string(snapshot) +
                  ",\"unreadable_bytes\":0,\"host_only_sample_bytes\":0,\"warnings\":[]}\n");
}

std::string readFile(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void writeFile(const std::filesystem::path& path, std::string_view contents) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream << contents;
    if (!stream) throw std::runtime_error("could not write synthetic cache file");
}

std::map<std::string, std::string> cacheFiles(const std::filesystem::path& directory) {
    std::map<std::string, std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (entry.is_regular_file()) files.emplace(entry.path().filename().string(), readFile(entry.path()));
    }
    return files;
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
    int status = 0;
    std::string log;
    std::string frame;
    std::string dump;
};

Replay replay(const std::filesystem::path& tool, const std::filesystem::path& root, const char* name,
              const char* generic, const char* specialize) {
    const auto directory = root / name;
    std::filesystem::create_directories(directory);
    makeCapture(directory / "capture", Dispatches);
    const auto log = directory / "replay.log";
    const auto frames = directory / "frames";
    setVariable("KYTY_GENERIC_COMPUTE_VARIANT", generic);
    setVariable("KYTY_GENERIC_COMPUTE_SPECIALIZE", specialize);
    const auto command = quote(tool) + " " + quote(directory / "capture") +
                         " --strict --no-synthesize --repeat 1 --cold-pipelines --frames " + quote(frames) + " > " +
                         quote(log) + " 2>&1";
    std::fflush(nullptr);
#ifdef _WIN32
    const int status = std::system(('"' + command + '"').c_str());
#else
    const int status = std::system(command.c_str());
#endif
    Replay result;
    result.status = status;
    result.log = readFile(log);
    result.frame = readFile(frames / "replay-0.bmp");
    result.completed = status == 0 && !result.frame.empty();
    return result;
}

Replay preparedReplay(const std::filesystem::path& tool, const std::filesystem::path& root,
                      const char* scenario, const char* phase, std::span<const Dispatch> dispatches,
                      bool wait_manifest, bool cold_pipelines = true, int buffer_format = -1) {
    const auto directory = root / scenario;
    const auto run = directory / phase;
    std::filesystem::create_directories(directory / "app0" / "sce_sys");
    std::filesystem::create_directories(run);
    {
        std::ofstream param(directory / "app0" / "sce_sys" / "param.json", std::ios::binary | std::ios::trunc);
        param << "{\"titleId\":\"PREP00001\",\"appVersion\":\"01.00\"}\n";
        if (!param) throw std::runtime_error("could not write synthetic title metadata");
    }
    makeCapture(run / "capture", dispatches, buffer_format);
    const auto log = run / "replay.log";
    const auto frames = run / "frames";
    const auto dump = run / "output.bin";
    const auto command = quote(tool) + " " + quote(run / "capture") +
                         " --strict --no-synthesize --repeat 1" +
                         (cold_pipelines ? " --cold-pipelines" : "") +
                         (wait_manifest ? " --wait-manifest" : "") + " --frames " + quote(frames) +
                         " --dump \"" + std::to_string(Output) + ":" +
                         std::to_string(Width * Rows * 4u) + ":" + dump.string() + "\"" +
                         " > " + quote(log) + " 2>&1";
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
    result.status = status;
    result.log = readFile(log);
    result.frame = readFile(frames / "replay-0.bmp");
    result.dump = readFile(dump);
    result.completed = status == 0 && !result.frame.empty() && result.dump.size() == Width * Rows * 4u;
    return result;
}

std::size_t count(const std::string& text, std::string_view line) {
    std::size_t found = 0;
    for (auto at = text.find(line); at != std::string::npos; at = text.find(line, at + line.size())) ++found;
    return found;
}

bool vulkanUnavailable(const Replay& result) {
    if (result.status == 0) return false;
    constexpr std::array<std::string_view, 5> diagnostics{
        "Could not find suitable device:",
        "kyty presentation: the Vulkan loader offers no window surface extension",
        "Unable to find a compatible Vulkan Driver",
        "Could not load Vulkan",
        " is required, but loader supports only "};
    return std::ranges::any_of(diagnostics, [&result](std::string_view diagnostic) {
        return result.log.find(diagnostic) != std::string::npos;
    });
}

std::vector<std::string_view> readyPipelineIds(const std::string& log) {
    std::vector<std::string_view> ids;
    const std::string_view text(log);
    for (auto at = text.find(ReadyLine); at != std::string_view::npos;
         at = text.find(ReadyLine, at + ReadyLine.size())) {
        const auto start = at + ReadyLine.size();
        if (text.size() - start < 16) return {};
        ids.push_back(text.substr(start, 16));
    }
    return ids;
}

void printTail(const std::string& log) {
    constexpr std::size_t TailBytes = 4000;
    std::cerr << (log.size() > TailBytes ? log.substr(log.size() - TailBytes) : log) << '\n';
}

std::uint64_t manifestCompute(const std::string& log) {
    const auto at = log.rfind("; compute pipelines ");
    unsigned built = 0, cached = 0, failed = 0;
    if (at == std::string::npos ||
        std::sscanf(log.c_str() + at, "; compute pipelines %u built, %u cached, %u failed", &built, &cached, &failed) != 3 ||
        failed != 0) return UINT64_MAX;
    return static_cast<std::uint64_t>(built) + cached;
}

bool changedOutput(std::string_view output) {
    if (output.size() != RowBytes) return false;
    for (std::size_t at = 0; at < output.size(); at += sizeof(std::uint32_t)) {
        std::uint32_t value = 0;
        std::memcpy(&value, output.data() + at, sizeof(value));
        if (value == Fill) return false;
    }
    return true;
}

int prepared(const std::filesystem::path& tool, const std::filesystem::path& root) {
    setVariable("KYTY_PIPELINE_MANIFEST", "1");
    setVariable("KYTY_RECORD_PIPELINE_MANIFEST", "1");
    setVariable("KYTY_GENERIC_COMPUTE_VARIANT", "0");
    setVariable("KYTY_GENERIC_COMPUTE_SPECIALIZE", "0");
    setVariable("KYTY_SHADER_VARIANT_LOG", "1");
    setVariable("KYTY_ASYNC_PIPELINES", "0");
    setVariable("KYTY_GPU_PIPELINE", "0");
    setVariable("KYTY_PIPELINE_STALL_LOG_MS", "0");
    setVariable("ANYPS5_NO_SHADER_CACHE", "1");
    const auto require = [&](bool condition, const char* message, const Replay& result) {
        if (condition) return;
        std::cerr << "prepared replay files: " << root << '\n';
        printTail(result.log);
        throw std::runtime_error(message);
    };
    const auto seed = preparedReplay(tool, root, "both", "seed", PreparedDispatches, false);
    if (!seed.completed) {
        std::cerr << "prepared replay files: " << root << '\n';
        printTail(seed.log);
        if (std::getenv("ANYPS5_REQUIRE_VULKAN") == nullptr && vulkanUnavailable(seed)) return 77;
        throw std::runtime_error("the two-variant seed replay did not complete");
    }
    const auto both_cache = root / "both" / "_PipelineCache";
    const auto cache_file = both_cache / "PREP00001_01.00.kpm";
    const auto code_file = both_cache / "PREP00001_01.00.code";
    require(std::filesystem::is_regular_file(cache_file) && std::filesystem::file_size(cache_file) > 0 &&
                std::filesystem::is_regular_file(code_file) && std::filesystem::file_size(code_file) > 0,
            "the seed did not save a manifest and shader code", seed);
    require(readyPipelineIds(seed.log).empty() && changedOutput(std::string_view(seed.dump).substr(0, RowBytes)) &&
                changedOutput(std::string_view(seed.dump).substr(RowBytes, RowBytes)) &&
                seed.dump.substr(0, RowBytes) != seed.dump.substr(RowBytes, RowBytes) &&
                seed.log.find("\"dispatches\":2.0") != std::string::npos,
            "the two seed dispatches did not produce distinct output values", seed);

    const auto warm = preparedReplay(tool, root, "both", "warm", PreparedDispatches, true);
    const auto warm_ready = readyPipelineIds(warm.log);
    require(warm.completed && warm.dump == seed.dump && warm.frame == seed.frame &&
                warm.log.find("Pipeline manifest: 2 modules, 0 pipelines in ") != std::string::npos &&
                manifestCompute(warm.log) == 2 &&
                warm_ready.size() == 2 && warm_ready[0] != warm_ready[1] &&
                warm.log.find("compute-sync") == std::string::npos &&
                warm.log.find("compute-wait") == std::string::npos &&
                warm.log.find("TEMPORARY COMPUTE DISPATCH SKIP") == std::string::npos &&
                warm.log.find("\"dispatches\":2.0") != std::string::npos &&
                warm.log.find("\"unfinished\":0") != std::string::npos &&
                warm.log.find("\"skipped_bytes\":0") != std::string::npos,
            "the prepared variants were not both served on first use without a pipeline wait", warm);

    const auto only_a = std::span<const Dispatch>(PreparedDispatches.data(), 1);
    const auto only_b = std::span<const Dispatch>(PreparedDispatches.data() + 1, 1);
    const auto control_seed = preparedReplay(tool, root, "one", "seed", only_a, false);
    require(control_seed.completed && readyPipelineIds(control_seed.log).empty() &&
                control_seed.dump.substr(0, RowBytes) == seed.dump.substr(0, RowBytes) &&
                control_seed.log.find("\"dispatches\":1.0") != std::string::npos,
            "the one-variant control seed did not produce the first expected output", control_seed);
    const auto control_file = root / "one" / "_PipelineCache" / "PREP00001_01.00.kpm";
    require(std::filesystem::is_regular_file(control_file) && std::filesystem::file_size(control_file) > 0,
            "the one-variant control did not save its manifest", control_seed);
    const auto control = preparedReplay(tool, root, "one", "missing", only_b, true);
    require(control.completed && readyPipelineIds(control.log).empty() &&
                control.dump.substr(0, RowBytes) == seed.dump.substr(RowBytes, RowBytes) &&
                control.log.find("Pipeline manifest: 1 modules, 0 pipelines in ") != std::string::npos &&
                manifestCompute(control.log) == 1 &&
                count(control.log, "compute-sync") == 1 &&
                control.log.find("\"dispatches\":1.0") != std::string::npos &&
                control.log.find("\"unfinished\":0") != std::string::npos,
            "omitting the second variant did not expose its first-use pipeline miss", control);

    const auto recooked = preparedReplay(tool, root, "one", "recooked", only_b, true);
    const auto recooked_release = recooked.log.find("[kyty-startup] manifest_release");
    const auto recooked_dispatch = recooked.log.find("[kyty-startup] first_dispatch");
    require(recooked.completed && recooked.dump == control.dump && recooked.frame == control.frame &&
                manifestCompute(recooked.log) == 2 && readyPipelineIds(recooked.log).size() == 1 &&
                recooked_dispatch != std::string::npos && recooked_release < recooked_dispatch &&
                recooked.log.find(BuildLine, recooked_release) == std::string::npos &&
                recooked.log.find("compute-sync") == std::string::npos &&
                recooked.log.find("compute-wait") == std::string::npos &&
                recooked.log.find("\"dispatches\":1.0") != std::string::npos &&
                recooked.log.find("\"unfinished\":0") != std::string::npos,
            "the observed variant was not recooked before its next first use", recooked);

    const auto refused_seed = preparedReplay(tool, root, "refused", "seed", only_a, false);
    require(refused_seed.completed && count(refused_seed.log, UnservedLine) == 0,
            "the seed of the refused variant did not complete", refused_seed);
    setVariable("KYTY_GENERIC_COMPUTE_VARIANT", "1");
    const auto refused = preparedReplay(tool, root, "refused", "missing", only_b, true);
    setVariable("KYTY_GENERIC_COMPUTE_VARIANT", "0");
    require(refused.completed && refused.dump.substr(0, RowBytes) == seed.dump.substr(RowBytes, RowBytes) &&
                readyPipelineIds(refused.log).empty() && count(refused.log, ServeLine) == 0 &&
                count(refused.log, "compute-sync") == 1,
            "a prepared variant of another table must not serve the dispatch", refused);
    require(count(refused.log, UnservedLine) == 1 &&
                refused.log.find(" variants 1 align placement rebind same-addressing @") != std::string::npos,
            "a dispatch that no prepared variant serves must name the rule that refused the closest one", refused);

    const std::array<Dispatch, 1> unstructured{{{only_a[0].table, only_a[0].count, 16u, 1u}}};
    auto structured = unstructured;
    structured[0].bounds = 0;
    const auto bounds_seed = preparedReplay(tool, root, "bounds", "seed", unstructured, false);
    const auto exact = preparedReplay(tool, root, "exact-bounds", "control", structured, false);
    require(bounds_seed.completed && exact.completed && bounds_seed.dump != exact.dump &&
                changedOutput(std::string_view(bounds_seed.dump).substr(0, RowBytes)),
            "the two bounds modes must produce different results for writes past the first record", exact);
    setVariable("KYTY_GENERIC_COMPUTE_VARIANT", "1");
    setVariable("KYTY_GENERIC_COMPUTE_SPECIALIZE", "1");
    setVariable("KYTY_ASYNC_PIPELINES", "1");
    const auto served = preparedReplay(tool, root, "bounds", "first-use", structured, true);
    require(served.completed && served.dump == exact.dump && served.frame == exact.frame,
            "a pipeline prepared from a recipe with other bounds must enforce the live record bounds", served);
    require(served.log.find("\"dispatches\":1.0") != std::string::npos,
            "the replay served by the prepared pipeline must report its one dispatch", served);
    const auto first_dispatch = served.log.find("[kyty-startup] first_dispatch");
    require(manifestCompute(served.log) == 1 && readyPipelineIds(served.log).size() == 1 &&
                count(served.log, ServeLine) == 0 &&
                served.log.find("[kyty-variant] specialize stage=CS") == std::string::npos &&
                first_dispatch != std::string::npos && served.log.find(BuildLine, first_dispatch) == std::string::npos,
            "a pipeline prepared from a recipe with other bounds must be the variant its first dispatch requests", served);
    require(served.log.find("compute-sync") == std::string::npos && served.log.find("compute-wait") == std::string::npos,
            "a pipeline prepared from a recipe with other bounds must not wait on its first dispatch", served);

    const auto formatted_control = preparedReplay(tool, root, "format-control", "run", only_a, false, true, Format8888);
    const auto integer_control = preparedReplay(tool, root, "integer-control", "run", only_a, false, true, Format32UInt);
    require(formatted_control.completed && integer_control.completed && formatted_control.dump != integer_control.dump,
            "normalized and integer buffer reads must return different values", formatted_control);
    setVariable("KYTY_GENERIC_COMPUTE_VARIANT", "1");
    const auto empty = preparedReplay(tool, root, "formats", "empty", only_a, false, true, 0);
    require(empty.completed && empty.dump.substr(0, Lanes * 4u) == std::string(Lanes * 4u, '\0'),
            "the empty formatted buffer must read zero for each lane", empty);
    const auto normalized = preparedReplay(tool, root, "formats", "normalized", only_a, true, true, Format8888);
    const auto integer = preparedReplay(tool, root, "formats", "integer", only_a, true, true, Format32UInt);
    require(normalized.completed && normalized.dump == formatted_control.dump && count(normalized.log, ServeLine) != 0 &&
                integer.completed && integer.dump == integer_control.dump && count(integer.log, ServeLine) != 0,
            "the fallback recorded with an empty buffer must serve both populated formats", normalized);

    if (std::getenv("APS5_REPLAY_KEEP_ARTIFACTS") == nullptr) {
        std::filesystem::remove_all(root);
    } else {
        std::cout << "prepared replay files: " << root << '\n';
    }
    std::cout << "kyty_shim_prepared_variant_first_use: ok (2 prepared native hits, 0 waits; omitted variant: 1 compute-sync miss; "
                 "recook: ready before first use, identical output, 0 waits)\n";
    return 0;
}

int warmupRelease(const std::filesystem::path& tool, const std::filesystem::path& root) {
    setVariable("KYTY_PIPELINE_MANIFEST", "0");
    setVariable("KYTY_RECORD_PIPELINE_MANIFEST", "0");
    setVariable("ANYPS5_NO_SHADER_CACHE", "0");
    setVariable("KYTY_GENERIC_COMPUTE_VARIANT", "0");
    setVariable("KYTY_GENERIC_COMPUTE_SPECIALIZE", "0");
    setVariable("KYTY_SHADER_VARIANT_LOG", "1");
    setVariable("KYTY_ASYNC_PIPELINES", "0");
    setVariable("KYTY_GPU_PIPELINE", "0");
    constexpr std::string_view Released = " compute pipelines released after filling the driver cache";
    const auto require = [&](bool condition, const char* message, const Replay& result) {
        if (condition) return;
        std::cerr << "warm-up release replay files: " << root << '\n';
        printTail(result.log);
        throw std::runtime_error(message);
    };
    const auto run = [&](const char* phase) {
        return preparedReplay(tool, root, "store", phase, PreparedDispatches, false, false);
    };
    const auto seed = run("seed");
    if (!seed.completed) {
        std::cerr << "warm-up release replay files: " << root << '\n';
        printTail(seed.log);
        if (vulkanUnavailable(seed)) return 77;
        throw std::runtime_error("the shader-store seed replay did not complete");
    }
    require(std::filesystem::is_regular_file(root / "store" / "_PipelineCache" / "PREP00001.shaders") &&
                seed.log.find(Released) == std::string::npos,
            "the seed replay did not save a shader store, or released pipelines without one", seed);

    const auto released = run("release");
    require(released.completed && released.dump == seed.dump &&
                released.log.find("Shader cache: loaded ") != std::string::npos &&
                released.log.find("Shader cache: loaded 0 programs") == std::string::npos &&
                released.log.find(Released) != std::string::npos,
            "the warm replay did not release its warmed compute pipelines and give the same output", released);

    setVariable("KYTY_PIPELINE_WARMUP_RELEASE", "0");
    const auto kept = run("keep");
    require(kept.completed && kept.dump == seed.dump && kept.log.find(Released) == std::string::npos,
            "with KYTY_PIPELINE_WARMUP_RELEASE=0 the warm replay released pipelines or changed its output", kept);

    if (std::getenv("APS5_REPLAY_KEEP_ARTIFACTS") == nullptr) {
        std::filesystem::remove_all(root);
    } else {
        std::cout << "warm-up release replay files: " << root << '\n';
    }
    std::cout << "kyty_shim_warmup_release: ok (warmed compute pipelines released and created again with the same "
                 "output; kept with the setting off)\n";
    return 0;
}

int rtStatsCache(const std::filesystem::path& tool, const std::filesystem::path& root) {
    setVariable("KYTY_NATIVE_RT", "1");
    setVariable("KYTY_RT_STATS", "0");
    setVariable("KYTY_GENERIC_COMPUTE_VARIANT", "0");
    setVariable("KYTY_GENERIC_COMPUTE_SPECIALIZE", "0");
    setVariable("KYTY_SHADER_VARIANT_LOG", "1");
    setVariable("KYTY_ASYNC_PIPELINES", "0");
    setVariable("KYTY_GPU_PIPELINE", "0");
    const auto dispatches = std::span<const Dispatch>(PreparedDispatches.data(), 1);
    const auto require = [&](bool condition, const char* message, const Replay& result) {
        if (condition) return;
        std::cerr << "RT statistics cache replay files: " << root << '\n';
        printTail(result.log);
        throw std::runtime_error(message);
    };
    const auto run = [&](const char* scenario, const char* phase, bool wait_manifest) {
        return preparedReplay(tool, root, scenario, phase, dispatches, wait_manifest, false);
    };

    setVariable("KYTY_PIPELINE_MANIFEST", "0");
    setVariable("KYTY_RECORD_PIPELINE_MANIFEST", "0");
    setVariable("ANYPS5_NO_SHADER_CACHE", "0");
    const auto store_seed = run("store", "normal-seed", false);
    if (!store_seed.completed) {
        std::cerr << "RT statistics cache replay files: " << root << '\n';
        printTail(store_seed.log);
        if (store_seed.log.find("asks for native ray tracing") != std::string::npos ||
            vulkanUnavailable(store_seed)) return 77;
        throw std::runtime_error("the normal shader-store seed replay did not complete");
    }
    const auto store = root / "store" / "_PipelineCache";
    const auto default_store = store / "PREP00001.shaders";
    require(std::filesystem::is_regular_file(default_store), "the normal run did not save a shader store", store_seed);
    const auto store_bytes = readFile(default_store);
    require(!store_bytes.empty(), "the normal shader store is empty", store_seed);
    const auto normal_driver = (std::filesystem::path("_PipelineCache") / "PREP00001").string();
    const auto stats_driver = (std::filesystem::path("_PipelineCache") / "rt-stats" / "PREP00001").string();
    require(store_seed.log.find("Vulkan pipeline cache: initializing " + normal_driver) != std::string::npos,
            "the normal run did not select the normal Vulkan pipeline cache", store_seed);
    const auto normal_store_files = cacheFiles(store);

    setVariable("KYTY_RT_STATS", "1");
    const auto store_stats = run("store", "stats", false);
    require(store_stats.completed && store_stats.dump == store_seed.dump &&
                store_stats.log.find("native ray tracing on") != std::string::npos &&
                cacheFiles(store) == normal_store_files &&
                std::filesystem::is_regular_file(store / "rt-stats" / "PREP00001.shaders") &&
                readFile(default_store) == store_bytes &&
                readFile(store / "rt-stats" / "PREP00001.shaders") == store_bytes &&
                store_stats.log.find("Vulkan pipeline cache: initializing " + stats_driver) != std::string::npos &&
                count(store_stats.log, BuildLine) != 0,
            "the statistics run changed the normal shader or Vulkan pipeline cache", store_stats);

    setVariable("KYTY_RT_STATS", "0");
    const auto store_warm = run("store", "normal-warm", false);
    require(store_warm.completed && store_warm.dump == store_seed.dump &&
                store_warm.log.find("Shader cache: loaded ") != std::string::npos &&
                store_warm.log.find("Shader cache: loaded 0 programs") == std::string::npos &&
                store_warm.log.find("Shader cache: replacing ") == std::string::npos,
            "the normal shader store did not load warm after the statistics run", store_warm);

    setVariable("ANYPS5_NO_SHADER_CACHE", "1");
    setVariable("KYTY_PIPELINE_MANIFEST", "1");
    setVariable("KYTY_RECORD_PIPELINE_MANIFEST", "1");
    const auto cache = root / "manifest" / "_PipelineCache";
    const auto normal_use = cache / "PREP00001_01.00.use";
    const auto stats_use = cache / "rt-stats" / "PREP00001_01.00.use";
    writeFile(normal_use, "# kyty shader use order v1\nS\n1111111111111111\n");
    const auto manifest_seed = run("manifest", "normal-seed", false);
    require(manifest_seed.completed &&
                manifest_seed.log.find("1 shaders used in 1 earlier sessions go first, 0 of them in the first minute "
                                       "of the last one (" +
                                       (std::filesystem::path("_PipelineCache") / normal_use.filename()).string()) !=
                    std::string::npos,
            "the normal manifest run did not read its use order", manifest_seed);
    const auto default_manifest = cache / "PREP00001_01.00.kpm";
    const auto default_code = cache / "PREP00001_01.00.code";
    require(std::filesystem::is_regular_file(default_manifest) && std::filesystem::is_regular_file(default_code),
            "the normal run did not save its pipeline manifest and code", manifest_seed);
    const auto manifest_bytes = readFile(default_manifest);
    const auto normal_manifest_files = cacheFiles(cache);
    const auto code_bytes = readFile(default_code);

    writeFile(stats_use, "# kyty shader use order v1\nS\n2222222222222222\n");
    setVariable("KYTY_RT_STATS", "1");
    const auto manifest_stats = run("manifest", "stats", false);
    require(manifest_stats.completed && manifest_stats.dump == manifest_seed.dump &&
                cacheFiles(cache) == normal_manifest_files &&
                manifest_stats.log.find("1 shaders used in 1 earlier sessions go first, 0 of them in the first minute "
                                        "of the last one (" +
                                        (std::filesystem::path("_PipelineCache") / "rt-stats" /
                                         stats_use.filename()).string()) != std::string::npos &&
                manifest_stats.log.find("Vulkan pipeline cache: initializing " + stats_driver) != std::string::npos &&
                readFile(default_manifest) == manifest_bytes && readFile(default_code) == code_bytes &&
                std::filesystem::is_regular_file(cache / "rt-stats" / "PREP00001_01.00.kpm") &&
                std::filesystem::is_regular_file(cache / "rt-stats" / "PREP00001_01.00.code"),
            "the statistics run changed the normal pipeline manifest or code store", manifest_stats);

    setVariable("KYTY_RT_STATS", "0");
    const auto manifest_warm = run("manifest", "normal-warm", true);
    require(manifest_warm.completed && manifest_warm.dump == manifest_seed.dump &&
                manifest_warm.log.find("Pipeline manifest: 1 modules, 0 pipelines in ") != std::string::npos &&
                manifest_warm.log.find("Pipeline manifest: wrote ") == std::string::npos &&
                readFile(default_manifest) == manifest_bytes,
            "the normal pipeline manifest did not load warm after the statistics run", manifest_warm);

    if (std::getenv("APS5_REPLAY_KEEP_ARTIFACTS") == nullptr) {
        std::filesystem::remove_all(root);
    } else {
        std::cout << "RT statistics cache replay files: " << root << '\n';
    }
    std::cout << "kyty_shim_rt_stats_cache_isolation: ok (normal shader store and manifest stayed warm)\n";
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        if (argc != 2 && (argc != 3 || (std::strcmp(argv[2], "--prepared") != 0 &&
                                          std::strcmp(argv[2], "--rt-stats-cache") != 0 &&
                                          std::strcmp(argv[2], "--warmup-release") != 0))) {
            throw std::runtime_error("usage: kyty_shim_generic_compute_replay_tests <agc_frame_replay> "
                                     "[--prepared|--rt-stats-cache|--warmup-release]");
        }
        const std::filesystem::path tool = argv[1];
        const auto root = std::filesystem::temp_directory_path() /
                          ("kyty-generic-compute-replay-" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(root);
        if (argc == 3) {
            if (std::strcmp(argv[2], "--prepared") == 0) return prepared(tool, root);
            if (std::strcmp(argv[2], "--warmup-release") == 0) return warmupRelease(tool, root);
            return rtStatsCache(tool, root);
        }
        const bool vulkan_required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
        const char* setting = std::getenv("KYTY_GENERIC_COMPUTE_SPECIALIZE");
        const bool specialize = setting == nullptr || std::strcmp(setting, "0") != 0;
        setVariable("KYTY_SHADER_VARIANT_LOG", "1");
        const auto expected = replay(tool, root, "specialized", "0", "0");
        if (!expected.completed) {
            std::cerr << "specialized replay did not complete" << (vulkan_required ? "" : "; skipping (no usable Vulkan device?)")
                      << '\n';
            printTail(expected.log);
            return vulkan_required ? 1 : 77;
        }
        const auto result = replay(tool, root, "generic", "1", specialize ? "1" : "0");
        const auto builds = count(result.log, BuildLine);
        const auto serves = count(result.log, ServeLine);
        const auto widens = count(result.log, WidenLine);
        std::string failure;
        if (!result.completed) {
            failure = "the replay with generic variants failed";
        } else if (result.frame != expected.frame) {
            failure = "a dispatch run on a generic variant wrote other bytes than its specialized module";
        } else if (count(expected.log, BuildLine) != 4 || count(expected.log, ServeLine) != 0) {
            failure = "with generic variants off, the four shapes should build four modules and serve none (" +
                      std::to_string(count(expected.log, BuildLine)) + " builds)";
        } else if (!specialize && (builds != 2 || serves != 2 || widens != 1)) {
            failure = "the plain tables and the mixed table should run on built modules, and the first Uint table "
                      "should build the widened shape (" + std::to_string(builds) + " builds, " +
                      std::to_string(serves) + " serves, " + std::to_string(widens) + " widened)";
        } else if (specialize && (builds < 2 || serves == 0 || widens != 1)) {
            failure = "dispatches should run on generic variants while their own modules build (" +
                      std::to_string(builds) + " builds, " + std::to_string(serves) + " serves, " +
                      std::to_string(widens) + " widened)";
        }
        if (!failure.empty()) {
            std::cerr << failure << '\n';
            printTail(result.log);
            return 1;
        }
        std::filesystem::remove_all(root);
        std::cout << "kyty_shim_generic_compute_replay" << (specialize ? "" : "_wide") << ": ok (" << builds
                  << " builds, " << serves << " serves, " << widens << " widened)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
