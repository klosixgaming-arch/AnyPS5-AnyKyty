#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "common/parallelFor.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/manifestStartup.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderCompiler.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <locale>
#include <magic_enum.hpp>
#include <optional>
#include <ranges>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <xxhash.h>

template <>
struct magic_enum::customize::enum_range<Libs::Graphics::Prospero::BufferFormat> {
	static constexpr int min = 0;
	static constexpr int max = 255;
};

namespace Libs::Graphics {

namespace {

using ShaderRecompiler::IR::Io;
using ShaderRecompiler::IR::IoAll;
using ShaderRecompiler::IR::ResourceSpecialization;
using ShaderRecompiler::IR::Writer;

using ManifestText::ParseNumber;
using ManifestText::Split;

constexpr std::string_view ManifestHeader = "# kyty pipeline manifest v";

static_assert(sizeof(ShaderMeshInputInfo) == 60, "name the new field");
static_assert(sizeof(ShaderComputeInputInfo) == 104, "name the new field");
static_assert(sizeof(PipelineRenderingState) == 44, "name the new field");
static_assert(sizeof(PipelineVertexInputState) == 322, "name the new field");
#if defined(ANYPS5_KYTY)
static_assert(sizeof(PipelineStaticParameters) == 130, "name the new field");
#else
static_assert(sizeof(PipelineStaticParameters) == 126, "name the new field");
#endif

std::string_view TrimPrefix(std::string_view name, std::string_view prefix) {
	return name.starts_with(prefix) && name.size() > prefix.size() ? name.substr(prefix.size())
	                                                               : name;
}

constexpr char HexDigits[] = "0123456789abcdef";

inline bool StartsLikeSigned(std::string_view text) {
	if (text.empty()) return false;
	const char c = text[0];
	return (c >= '0' && c <= '9') || c == '-';
}

inline bool StartsLikeNumber(std::string_view text) {
	if (text.empty()) return false;
	const char c = text[0];
	return c >= '0' && c <= '9';
}

inline size_t HashKey(std::string_view key) {
	if (key.empty()) return 0;
	return (static_cast<size_t>(static_cast<unsigned char>(key.front())) * 33u) ^
	       (static_cast<size_t>(static_cast<unsigned char>(key.back())) * 131u) ^
	       (static_cast<size_t>(static_cast<unsigned char>(key[key.size() >> 1u])) * 17u) ^
	       (key.size() * 7u);
}

struct HashBuffer {
	static constexpr size_t StackCap = 1024;
	uint8_t                 stack[StackCap];
	size_t                  size = 0;
	std::vector<uint8_t>    heap;

	void Raw(const void* data, size_t len) {
		if (len == 0) return;
		const auto* src = static_cast<const uint8_t*>(data);
		if (heap.empty()) {
			if (size + len <= StackCap) {
				std::memcpy(stack + size, src, len);
				size += len;
				return;
			}
			heap.reserve(std::max<size_t>(StackCap * 2u, size + len));
			heap.insert(heap.end(), stack, stack + size);
		}
		heap.insert(heap.end(), src, src + len);
	}

	[[nodiscard]] uint64_t Digest() const {
		return heap.empty() ? XXH3_64bits(stack, size) : XXH3_64bits(heap.data(), heap.size());
	}
};

template <class Fn>
void ForEachSplit(std::string_view text, char separator, Fn&& fn) {
	for (size_t start = 0;;) {
		const auto end = text.find(separator, start);
		const auto len = end == std::string_view::npos ? text.size() - start : end - start;
		if (!fn(text.substr(start, len))) return;
		if (end == std::string_view::npos) return;
		start = end + 1;
	}
}

template <class T>
void AppendDecimal(std::string& out, T value) {
	char buf[32];
	const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), value);
	if (ec == std::errc()) out.append(buf, static_cast<size_t>(end - buf));
}

void AppendHex(std::string& out, uint64_t value) {
	char buf[24];
	const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), value, 16);
	if (ec == std::errc()) out.append(buf, static_cast<size_t>(end - buf));
}

void AppendHexFixed(std::string& out, uint64_t value, size_t digits) {
	char buf[16];
	for (size_t i = digits; i-- > 0;) {
		buf[i] = HexDigits[value & 0xfu];
		value >>= 4u;
	}
	out.append(buf, digits);
}

template <class E>
struct VkTable {
	std::vector<std::pair<std::string, E>>        storage;
	std::unordered_map<std::string_view, E>       by_name;
	std::array<std::string_view, 512>             base_names {};
	std::unordered_map<int64_t, std::string_view> ext_names;
};

template <class E>
const VkTable<E>& GetVkTable() {
	static const VkTable<E> table = [] {
		VkTable<E> result;
		const auto add = [&](int64_t value) {
			const auto name = vk::to_string(static_cast<E>(value));
			if (!name.empty() && name.find_first_of(" (") == std::string::npos) {
				result.storage.emplace_back(name, static_cast<E>(value));
			}
		};
		for (int64_t value = 0; value < 512; value++) {
			add(value);
		}
		for (const int64_t extension: {54, 66, 153, 156, 330, 340, 460, 464, 470, 609}) {
			for (int64_t offset = 0; offset < 100; offset++) {
				add(1000000000 + extension * 1000 + offset);
			}
		}
		result.by_name.reserve(result.storage.size());
		for (const auto& [name, value]: result.storage) {
			const std::string_view view(name);
			result.by_name.emplace(view, value);
			const int64_t raw = static_cast<int64_t>(value);
			if (raw >= 0 && raw < static_cast<int64_t>(result.base_names.size())) {
				result.base_names[static_cast<size_t>(raw)] = view;
			} else {
				result.ext_names.emplace(raw, view);
			}
		}
		return result;
	}();
	return table;
}

template <class E>
std::string_view VkNameView(E value, char (&buf)[32], std::string& fallback) {
	const auto&   table = GetVkTable<E>();
	const int64_t raw   = static_cast<int64_t>(value);
	if (raw >= 0 && raw < static_cast<int64_t>(table.base_names.size())) {
		if (const auto view = table.base_names[static_cast<size_t>(raw)]; !view.empty()) return view;
	} else if (const auto found = table.ext_names.find(raw); found != table.ext_names.end()) {
		return found->second;
	}
	fallback = vk::to_string(value);
	if (fallback.empty() || fallback.find_first_of(" (") != std::string::npos) {
		const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), raw);
		if (ec == std::errc()) return {buf, static_cast<size_t>(end - buf)};
	}
	return fallback;
}

bool ParseSigned(std::string_view text, int64_t& value) {
	if (text.empty()) return false;
	const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
	return error == std::errc() && end == text.data() + text.size();
}

bool ParseFloat(std::string_view text, float& value) {
	if (text.empty()) return false;
#if defined(__cpp_lib_to_chars) && !defined(__APPLE__)
	const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
	return error == std::errc() && end == text.data() + text.size();
#else
	std::istringstream stream {std::string(text)};
	stream.imbue(std::locale::classic());
	stream >> value;
	return !stream.fail() && stream.eof();
#endif
}

template <class E>
bool ParseVk(std::string_view text, E& value) {
	if (StartsLikeSigned(text)) {
		int64_t number = 0;
		if (ParseSigned(text, number)) {
			value = static_cast<E>(number);
			return true;
		}
	}
	const auto& names = GetVkTable<E>().by_name;
	const auto  found = names.find(text);
	if (found == names.end()) return false;
	value = found->second;
	return true;
}

struct BufferFormatTable {
	std::array<std::string_view, 256>                        by_value {};
	std::unordered_map<std::string_view, Prospero::BufferFormat> by_name;
};

const BufferFormatTable& GetBufferFormatTable() {
	static const BufferFormatTable table = [] {
		BufferFormatTable result;
		constexpr auto    values = magic_enum::enum_values<Prospero::BufferFormat>();
		result.by_name.reserve(values.size());
		for (const auto value: values) {
			const auto raw = magic_enum::enum_name(value);
			if (raw.empty()) continue;
			const auto trimmed = TrimPrefix(raw, "k");
			const auto index   = static_cast<uint32_t>(value);
			if (index < result.by_value.size()) result.by_value[index] = trimmed;
			result.by_name.emplace(trimmed, value);
		}
		return result;
	}();
	return table;
}

std::string_view BufferFormatNameView(Prospero::BufferFormat format, char (&buf)[32]) {
	const auto&    table = GetBufferFormatTable();
	const uint32_t index = static_cast<uint32_t>(format);
	if (index < table.by_value.size() && !table.by_value[index].empty()) return table.by_value[index];
	const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), index);
	return ec == std::errc() ? std::string_view(buf, static_cast<size_t>(end - buf)) : std::string_view {};
}

bool ParseBufferFormat(std::string_view text, Prospero::BufferFormat& format) {
	if (StartsLikeNumber(text)) {
		uint64_t number = 0;
		if (ParseNumber(text, number)) {
			format = static_cast<Prospero::BufferFormat>(number);
			return true;
		}
	}
	const auto& names = GetBufferFormatTable().by_name;
	const auto  found = names.find(text);
	if (found == names.end()) return false;
	format = found->second;
	return true;
}

struct DimensionTable {
	static constexpr size_t                           Max = 16;
	std::array<std::string_view, Max>                 by_value {};
	std::vector<std::pair<std::string_view, ShaderRecompiler::Decoder::ImageDimension>> entries;
};

const DimensionTable& GetDimensionTable() {
	static const DimensionTable table = [] {
		DimensionTable result;
		for (const auto value: magic_enum::enum_values<ShaderRecompiler::Decoder::ImageDimension>()) {
			const auto raw = magic_enum::enum_name(value);
			if (raw.empty()) continue;
			const auto     trimmed = TrimPrefix(raw, "Dim");
			const uint32_t index   = static_cast<uint32_t>(value);
			if (index < result.by_value.size()) result.by_value[index] = trimmed;
			result.entries.emplace_back(trimmed, value);
		}
		return result;
	}();
	return table;
}

std::string_view DimensionNameView(ShaderRecompiler::Decoder::ImageDimension dimension, char (&buf)[32]) {
	const auto&    table = GetDimensionTable();
	const uint32_t index = static_cast<uint32_t>(dimension);
	if (index < table.by_value.size() && !table.by_value[index].empty()) return table.by_value[index];
	const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), index);
	return ec == std::errc() ? std::string_view(buf, static_cast<size_t>(end - buf)) : std::string_view {};
}

bool ParseDimension(std::string_view text, ShaderRecompiler::Decoder::ImageDimension& dimension) {
	for (const auto& [name, value]: GetDimensionTable().entries) {
		if (name.size() == text.size() && name == text) {
			dimension = value;
			return true;
		}
	}
	return false;
}

template <class E>
struct GuestTable {
	std::vector<std::pair<E, std::string_view>> entries;
	std::array<std::string_view, 16>            by_value {};
};

template <class E>
const GuestTable<E>& GetGuestTable() {
	static const GuestTable<E> table = [] {
		GuestTable<E> result;
		for (const auto value: magic_enum::enum_values<E>()) {
			const auto name = magic_enum::enum_name(value);
			if (name.empty()) continue;
			result.entries.emplace_back(value, name);
			const int64_t raw = static_cast<int64_t>(value);
			if (raw >= 0 && raw < static_cast<int64_t>(result.by_value.size())) {
				result.by_value[static_cast<size_t>(raw)] = name;
			}
		}
		return result;
	}();
	return table;
}

template <class E>
std::string_view GuestNameView(E value, char (&buf)[32]) {
	const auto&   table = GetGuestTable<E>();
	const int64_t raw   = static_cast<int64_t>(value);
	if (raw >= 0 && raw < static_cast<int64_t>(table.by_value.size())) {
		if (const auto view = table.by_value[static_cast<size_t>(raw)]; !view.empty()) return view;
	} else {
		for (const auto& [entry, name]: table.entries) {
			if (entry == value) return name;
		}
	}
	const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), raw);
	return ec == std::errc() ? std::string_view(buf, static_cast<size_t>(end - buf)) : std::string_view {};
}

template <class E>
bool ParseGuest(std::string_view text, E& value) {
	if (StartsLikeSigned(text)) {
		int64_t number = 0;
		if (ParseSigned(text, number)) {
			value = static_cast<E>(number);
			return true;
		}
	}
	for (const auto& [entry, name]: GetGuestTable<E>().entries) {
		if (name.size() == text.size() && name == text) {
			value = entry;
			return true;
		}
	}
	return false;
}

constexpr std::array<std::pair<ShaderType, std::string_view>, 7> StageNames {{
    {ShaderType::Vertex, "vs"},
    {ShaderType::Pixel, "ps"},
    {ShaderType::Compute, "cs"},
    {ShaderType::Mesh, "mesh"},
    {ShaderType::Local, "ls"},
    {ShaderType::TessellationControl, "hs"},
    {ShaderType::TessellationEvaluation, "tes"},
}};

std::string_view StageName(ShaderType stage) {
	const auto found =
	    std::ranges::find(StageNames, stage, &std::pair<ShaderType, std::string_view>::first);
	return found == StageNames.end() ? std::string_view {} : found->second;
}

bool ParseStage(std::string_view text, ShaderType& stage) {
	const auto found =
	    std::ranges::find(StageNames, text, &std::pair<ShaderType, std::string_view>::second);
	if (found == StageNames.end()) return false;
	stage = found->first;
	return true;
}

class TextWriter {
public:
	static constexpr bool Reading = false;
	explicit TextWriter(std::string& text): m_text(text) {}

	std::string& Text() { return m_text; }

	void Value(std::string_view key, std::string_view value) {
		m_text += ' ';
		m_text += key;
		m_text += '=';
		m_text += value;
	}
	void AppendKeyPrefix(std::string_view key) {
		m_text += ' ';
		m_text += key;
		m_text += '=';
	}
	void HexFixed(std::string_view key, uint64_t value, size_t digits) {
		AppendKeyPrefix(key);
		AppendHexFixed(m_text, value, digits);
	}
	template <class T>
	void Dec(std::string_view key, const T& value, T def) {
		if (value != def) {
			AppendKeyPrefix(key);
			AppendDecimal(m_text, static_cast<std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>>(value));
		}
	}
	template <class T>
	void Hex(std::string_view key, const T& value, T def) {
		if (value != def) {
			AppendKeyPrefix(key);
			AppendHex(m_text, static_cast<uint64_t>(static_cast<std::make_unsigned_t<T>>(value)));
		}
	}
	void Flag(std::string_view key, bool value, bool def = false) {
		if (value != def) {
			m_text += ' ';
			m_text += key;
		}
	}
	template <class T, size_t N>
	void DecList(std::string_view key, const T (&values)[N], const T (&defs)[N]) {
		size_t used = N;
		while (used > 0 && values[used - 1] == defs[used - 1])
			used--;
		if (used > 0) {
			AppendKeyPrefix(key);
			for (size_t i = 0; i < used; i++) {
				if (i > 0) m_text += ',';
				AppendDecimal(m_text,
				              static_cast<std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>>(values[i]));
			}
		}
	}
	void FloatList(std::string_view key, const float (&values)[2], const float (&defs)[2]) {
		if (std::memcmp(values, defs, sizeof(values)) != 0) {
			AppendKeyPrefix(key);
			char buffer[32];
			for (size_t i = 0; i < 2; i++) {
				if (i > 0) m_text += ',';
				const auto [end, ec] = std::to_chars(buffer, buffer + sizeof(buffer), values[i]);
				if (ec == std::errc()) m_text.append(buffer, static_cast<size_t>(end - buffer));
			}
		}
	}
	template <class E>
	void Guest(std::string_view key, E value, E def) {
		if (value != def) {
			char buf[32];
			Value(key, GuestNameView(value, buf));
		}
	}

private:
	std::string& m_text;
};

class TextReader {
public:
	static constexpr bool   Reading   = true;
	static constexpr size_t InlineCap = 64;
	static constexpr size_t Buckets   = 128;
	bool                    ok        = true;

	explicit TextReader(std::span<const std::string_view> tokens) {
		m_buckets.fill(-1);
		const size_t inline_count = std::min(tokens.size(), InlineCap);
		for (size_t i = 0; i < inline_count; i++) {
			const auto token  = tokens[i];
			const auto equals = token.find('=');
			const auto key    = token.substr(0, equals);
			const auto val    = equals == std::string_view::npos ? std::string_view {} : token.substr(equals + 1);
			m_inline[i]       = {key, val};
			size_t slot       = HashKey(key) & (Buckets - 1u);
			for (;;) {
				const int16_t cur = m_buckets[slot];
				if (cur < 0) {
					m_buckets[slot] = static_cast<int16_t>(i);
					break;
				}
				if (m_inline[static_cast<size_t>(cur)].first == key) break;
				slot = (slot + 1u) & (Buckets - 1u);
			}
		}
		if (tokens.size() > InlineCap) {
			m_overflow.reserve(tokens.size() - InlineCap);
			for (size_t i = InlineCap; i < tokens.size(); i++) {
				const auto token  = tokens[i];
				const auto equals = token.find('=');
				m_overflow.emplace_back(
				    token.substr(0, equals),
				    equals == std::string_view::npos ? std::string_view {} : token.substr(equals + 1));
			}
		}
	}
	[[nodiscard]] std::optional<std::string_view> Find(std::string_view key) const {
		size_t slot = HashKey(key) & (Buckets - 1u);
		for (;;) {
			const int16_t idx = m_buckets[slot];
			if (idx < 0) break;
			const auto& [name, value] = m_inline[static_cast<size_t>(idx)];
			if (name.size() == key.size() && name == key) return value;
			slot = (slot + 1u) & (Buckets - 1u);
		}
		for (const auto& [name, value]: m_overflow) {
			if (name == key) return value;
		}
		return {};
	}
	template <class T>
	void Dec(std::string_view key, T& value, T) {
		if (const auto text = Find(key)) {
			int64_t number = 0;
			ok             = ok && ParseSigned(*text, number);
			value          = static_cast<T>(number);
		}
	}
	template <class T>
	void Hex(std::string_view key, T& value, T) {
		if (const auto text = Find(key)) {
			uint64_t number = 0;
			ok              = ok && ParseNumber(*text, number, 16);
			value           = static_cast<T>(number);
		}
	}
	void Flag(std::string_view key, bool& value, bool def = false) {
		value = Find(key) ? !def : def;
	}
	template <class T, size_t N>
	void DecList(std::string_view key, T (&values)[N], const T (&)[N]) {
		if (!ok) return;
		if (const auto text = Find(key)) {
			size_t i = 0;
			ForEachSplit(*text, ',', [&](std::string_view part) {
				if (i >= N) {
					ok = false;
					return false;
				}
				int64_t number = 0;
				ok             = ParseSigned(part, number);
				if (!ok) return false;
				values[i++] = static_cast<T>(number);
				return true;
			});
		}
	}
	void FloatList(std::string_view key, float (&values)[2], const float (&)[2]) {
		if (!ok) return;
		if (const auto text = Find(key)) {
			size_t i = 0;
			ForEachSplit(*text, ',', [&](std::string_view part) {
				if (i >= 2) {
					i++;
					ok = false;
					return false;
				}
				ok = ParseFloat(part, values[i++]);
				return ok;
			});
			ok = ok && i == 2;
		}
	}
	template <class E>
	void Guest(std::string_view key, E& value, E) {
		if (const auto text = Find(key)) {
			ok = ok && ParseGuest(*text, value);
		}
	}

private:
	using Field = std::pair<std::string_view, std::string_view>;
	std::array<Field, InlineCap> m_inline;
	std::array<int16_t, Buckets> m_buckets;
	std::vector<Field>           m_overflow;
};

struct WorkgroupKeys {
	std::string_view t;
	std::string_view lds;
	std::string_view scratch;
	std::string_view sub;
	std::string_view wave;
};

constexpr WorkgroupKeys PlainWorkgroupKeys {"t", "lds", "scratch", "sub", "wave"};
constexpr WorkgroupKeys MeshWorkgroupKeys {"mt", "mlds", "mscratch", "msub", "mwave"};

template <class V>
void VisitWorkgroup(V& v, const WorkgroupKeys& keys, ShaderWorkgroupInputInfo& info,
                    const ShaderWorkgroupInputInfo& base) {
	auto& [threads_num, lds_size_dwords, scratch_size_dwords, host_subgroup_size, wave_size] = info;
	v.DecList(keys.t, threads_num, base.threads_num);
	v.Dec(keys.lds, lds_size_dwords, base.lds_size_dwords);
	v.Dec(keys.scratch, scratch_size_dwords, base.scratch_size_dwords);
	v.Dec(keys.sub, host_subgroup_size, base.host_subgroup_size);
	v.Dec(keys.wave, wave_size, base.wave_size);
}

template <class V>
void VisitVertexInput(V& v, ShaderVertexInputInfo& info, const ShaderVertexInputInfo& base) {
	auto& [resources, resources_dst, buffers, stage, logical_stage, resources_num, fetch_attrib_reg,
	       fetch_buffer_reg, buffers_num, wave_size, scratch_size_dwords, lds_size_dwords,
	       pa_cl_vs_out_cntl, user_clip_planes, clip_space, mesh, tess, indirect_offsets,
	       indirect_draw, has_dynamic_vertex_fetch] = info;
	v.Dec("wave", wave_size, base.wave_size);
	v.Dec("scratch", scratch_size_dwords, base.scratch_size_dwords);
	v.Dec("lds", lds_size_dwords, base.lds_size_dwords);
	v.Hex("vsout", pa_cl_vs_out_cntl, base.pa_cl_vs_out_cntl);
	v.Hex("ucp", user_clip_planes, base.user_clip_planes);
	v.Dec("fa", fetch_attrib_reg, base.fetch_attrib_reg);
	v.Dec("fb", fetch_buffer_reg, base.fetch_buffer_reg);
	v.Flag("dyn", has_dynamic_vertex_fetch, base.has_dynamic_vertex_fetch);
	auto& [vertex_offset, instance_offset] = indirect_offsets;
	v.Dec("iv", vertex_offset, base.indirect_offsets.vertex);
	v.Dec("ii", instance_offset, base.indirect_offsets.instance);
	v.Flag("idraw", indirect_draw, base.indirect_draw);
	auto& [scale, offset, half_extent, enabled] = clip_space;
	v.Flag("clip", enabled, base.clip_space.enabled);
	v.FloatList("cscale", scale, base.clip_space.scale);
	v.FloatList("coffset", offset, base.clip_space.offset);
	VisitWorkgroup(v, MeshWorkgroupKeys, mesh, base.mesh);
	v.Dec("mprim", mesh.input_primitive, base.mesh.input_primitive);
	v.Dec("mops", mesh.output_primitive_size, base.mesh.output_primitive_size);
	v.Dec("mppg", mesh.primitives_per_group, base.mesh.primitives_per_group);
	v.Dec("mvpg", mesh.vertices_per_group, base.mesh.vertices_per_group);
	v.Dec("mmaxv", mesh.max_vertices, base.mesh.max_vertices);
	v.Dec("mmaxp", mesh.max_primitives, base.mesh.max_primitives);
	v.Dec("mprov", mesh.provoking_vertex, base.mesh.provoking_vertex);
	v.Flag("mfast", mesh.fast_launch, base.mesh.fast_launch);
#if defined(ANYPS5_KYTY)
	auto& [input_control_points, output_control_points, ls_stride, hs_stride, patch_base,
	       patch_size, domain, partitioning, output_topology, merged_hull] = tess;
	v.Dec("tmh", merged_hull, base.tess.merged_hull);
#else
	auto& [input_control_points, output_control_points, ls_stride, hs_stride, patch_base,
	       patch_size, domain, partitioning, output_topology] = tess;
#endif
	v.Dec("ticp", input_control_points, base.tess.input_control_points);
	v.Dec("tocp", output_control_points, base.tess.output_control_points);
	v.Dec("tls", ls_stride, base.tess.ls_stride);
	v.Dec("ths", hs_stride, base.tess.hs_stride);
	v.Dec("tpb", patch_base, base.tess.patch_base);
	v.Dec("tps", patch_size, base.tess.patch_size);
	v.Dec("tdom", domain, base.tess.domain);
	v.Dec("tpart", partitioning, base.tess.partitioning);
	v.Dec("ttopo", output_topology, base.tess.output_topology);
}

template <class V>
void VisitPixelInput(V& v, ShaderPixelInputInfo& info, const ShaderPixelInputInfo& base) {
#if defined(ANYPS5_KYTY)
	auto& [interpolator_settings, input_num, wave_size, ps_system_input_base,
	       custom_interpolation_mask, ps_perspective_center_vgpr, ps_perspective_sample_vgpr,
	       ps_perspective_centroid_vgpr, target_output_mode, target_shader_mask,
	       target_export_mapping, target_packed_unorm_mask, target_uint_mask, target_sint_mask,
	       target_round_mode, target_packed_blend_mask, target_packed_blend_tests,
	       target_packed_blend, scratch_size_dwords, lds_size_dwords, ps_pos_x, ps_pos_y, ps_pos_z,
	       ps_pos_w, ps_front_face, ps_front_face_all_bits, ps_ancillary, ps_no_perspective,
	       parameter_mode, ps_pixel_kill_enable, ps_depth_export_enable,
	       ps_sample_mask_export_enable, ps_sample_shading, dual_source_blending,
	       object_primitive_id, alpha_blend_source, ps_early_z, stage] = info;
	v.Hex("pbmask", target_packed_blend_mask, base.target_packed_blend_mask);
	v.Flag("pbtests", target_packed_blend_tests, base.target_packed_blend_tests);
	if constexpr (!V::Reading) {
		if (target_packed_blend != base.target_packed_blend) {
			v.AppendKeyPrefix("pblend");
			auto& out = v.Text();
			for (size_t i = 0; i < target_packed_blend.size(); i++) {
				if (i > 0) out += ',';
				AppendHex(out, target_packed_blend[i]);
			}
		}
	} else {
		if (const auto text = v.Find("pblend")) {
			size_t i = 0;
			ForEachSplit(*text, ',', [&](std::string_view part) {
				if (!v.ok) return false;
				if (i >= target_packed_blend.size()) {
					i++;
					v.ok = false;
					return false;
				}
				uint64_t value = 0;
				v.ok           = ParseNumber(part, value, 16) && value <= UINT32_MAX;
				if (!v.ok) return false;
				target_packed_blend[i++] = static_cast<uint32_t>(value);
				return true;
			});
			v.ok = v.ok && i == target_packed_blend.size();
		}
	}
#else
	auto& [interpolator_settings, input_num, wave_size, ps_system_input_base,
	       custom_interpolation_mask, ps_perspective_center_vgpr, ps_perspective_sample_vgpr,
	       ps_perspective_centroid_vgpr, target_output_mode, target_shader_mask,
	       target_export_mapping, target_packed_unorm_mask, target_uint_mask, target_sint_mask,
	       target_round_mode, scratch_size_dwords, lds_size_dwords, ps_pos_x, ps_pos_y, ps_pos_z,
	       ps_pos_w, ps_front_face, ps_front_face_all_bits, ps_ancillary, ps_no_perspective,
	       parameter_mode, ps_pixel_kill_enable, ps_depth_export_enable,
	       ps_sample_mask_export_enable, ps_sample_shading, dual_source_blending,
	       object_primitive_id, alpha_blend_source, ps_early_z, stage] = info;
#endif
	v.Dec("wave", wave_size, base.wave_size);
	v.Dec("scratch", scratch_size_dwords, base.scratch_size_dwords);
	v.Dec("lds", lds_size_dwords, base.lds_size_dwords);
	v.Dec("sysbase", ps_system_input_base, base.ps_system_input_base);
	v.Hex("custom", custom_interpolation_mask, base.custom_interpolation_mask);
	v.Dec("center", ps_perspective_center_vgpr, base.ps_perspective_center_vgpr);
	v.Dec("sample", ps_perspective_sample_vgpr, base.ps_perspective_sample_vgpr);
	v.Dec("centroid", ps_perspective_centroid_vgpr, base.ps_perspective_centroid_vgpr);
	v.Hex("smask", target_shader_mask, base.target_shader_mask);
	v.Hex("unorm", target_packed_unorm_mask, base.target_packed_unorm_mask);
	v.Hex("uint", target_uint_mask, base.target_uint_mask);
	v.Hex("sint", target_sint_mask, base.target_sint_mask);
	v.Hex("round", target_round_mode, base.target_round_mode);
	v.DecList("omode", target_output_mode, base.target_output_mode);
	v.Flag("posx", ps_pos_x, base.ps_pos_x);
	v.Flag("posy", ps_pos_y, base.ps_pos_y);
	v.Flag("posz", ps_pos_z, base.ps_pos_z);
	v.Flag("posw", ps_pos_w, base.ps_pos_w);
	v.Flag("face", ps_front_face, base.ps_front_face);
	v.Flag("faceall", ps_front_face_all_bits, base.ps_front_face_all_bits);
	v.Flag("anc", ps_ancillary, base.ps_ancillary);
	v.Flag("noper", ps_no_perspective, base.ps_no_perspective);
	v.Guest("param", parameter_mode, base.parameter_mode);
	v.Flag("kill", ps_pixel_kill_enable, base.ps_pixel_kill_enable);
	v.Flag("zexp", ps_depth_export_enable, base.ps_depth_export_enable);
	v.Flag("mexp", ps_sample_mask_export_enable, base.ps_sample_mask_export_enable);
	v.Flag("sshade", ps_sample_shading, base.ps_sample_shading);
	v.Flag("dual", dual_source_blending, base.dual_source_blending);
	v.Flag("primid", object_primitive_id, base.object_primitive_id);
	v.Guest("asrc", alpha_blend_source, base.alpha_blend_source);
	v.Flag("early", ps_early_z, base.ps_early_z);
	if constexpr (!V::Reading) {
		auto& out = v.Text();
		if (!std::ranges::equal(target_export_mapping, base.target_export_mapping)) {
			v.AppendKeyPrefix("emap");
			for (size_t i = 0; i < target_export_mapping.size(); i++) {
				if (i > 0) out += ',';
				AppendHex(out, target_export_mapping[i].packed);
			}
		}
		if (input_num > 0) {
			v.AppendKeyPrefix("in");
			for (uint32_t i = 0; i < input_num; i++) {
				if (i > 0) out += ',';
				AppendHex(out, interpolator_settings[i]);
			}
		}
	} else {
		if (const auto text = v.Find("emap")) {
			size_t i = 0;
			ForEachSplit(*text, ',', [&](std::string_view part) {
				if (!v.ok) return false;
				if (i >= target_export_mapping.size()) {
					i++;
					v.ok = false;
					return false;
				}
				uint64_t packed = 0;
				v.ok            = ParseNumber(part, packed, 16) && packed <= 0xff;
				if (!v.ok) return false;
				target_export_mapping[i++].packed = static_cast<uint8_t>(packed);
				return true;
			});
			v.ok = v.ok && i == target_export_mapping.size();
		}
		if (const auto text = v.Find("in")) {
			size_t i = 0;
			ForEachSplit(*text, ',', [&](std::string_view part) {
				if (!v.ok) return false;
				if (i >= std::size(interpolator_settings)) {
					v.ok = false;
					return false;
				}
				uint64_t value = 0;
				v.ok           = ParseNumber(part, value, 16);
				if (!v.ok) return false;
				interpolator_settings[i++] = static_cast<uint32_t>(value);
				return true;
			});
			if (v.ok) input_num = static_cast<uint32_t>(i);
		}
	}
}

template <class V>
void VisitComputeInput(V& v, ShaderComputeInputInfo& info, const ShaderComputeInputInfo& base) {
	VisitWorkgroup(v, PlainWorkgroupKeys, info, base);
	v.Hex("fm", info.float_mode, base.float_mode);
	v.Dec("tid", info.thread_ids_num, base.thread_ids_num);
	v.Dec("wgr", info.workgroup_register, base.workgroup_register);
	v.Flag("async", info.async_compute, base.async_compute);
	v.Flag("dims", info.dispatch_thread_dimensions, base.dispatch_thread_dimensions);
	v.Flag("ldsbuf", info.lds_storage, base.lds_storage);
	v.Flag("ithreads", info.dispatch_indirect_threads, base.dispatch_indirect_threads);
	v.Flag("tgsize", info.tg_size_en, base.tg_size_en);
	v.Flag("gx", info.group_id[0], base.group_id[0]);
	v.Flag("gy", info.group_id[1], base.group_id[1]);
	v.Flag("gz", info.group_id[2], base.group_id[2]);
}

class ElementWriter {
public:
	explicit ElementWriter(std::string& text): m_text(text), m_start(text.size()) {}

	void AppendKeyPrefix(std::string_view key) {
		if (m_text.size() > m_start) m_text += '/';
		m_text += key;
		m_text += ':';
	}
	void Value(std::string_view key, std::string_view value) {
		AppendKeyPrefix(key);
		m_text += value;
	}
	template <class T>
	void Dec(std::string_view key, const T& value, T def) {
		if (value != def) {
			AppendKeyPrefix(key);
			AppendDecimal(m_text, static_cast<std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>>(value));
		}
	}
	template <class T>
	void Hex(std::string_view key, const T& value, T def) {
		if (value != def) {
			AppendKeyPrefix(key);
			AppendHex(m_text, static_cast<uint64_t>(static_cast<std::make_unsigned_t<T>>(value)));
		}
	}
	void Flag(std::string_view key, bool value, bool def = false) {
		if (value != def) {
			if (m_text.size() > m_start) m_text += '/';
			m_text += key;
		}
	}
	void Format(std::string_view key, Prospero::BufferFormat value, Prospero::BufferFormat def) {
		if (value != def) {
			char buf[32];
			Value(key, BufferFormatNameView(value, buf));
		}
	}
	void Dimension(std::string_view key, ShaderRecompiler::Decoder::ImageDimension value,
	               ShaderRecompiler::Decoder::ImageDimension def) {
		if (value != def) {
			char buf[32];
			Value(key, DimensionNameView(value, buf));
		}
	}
	template <class E>
	void Guest(std::string_view key, E value, E def) {
		if (value != def) {
			char buf[32];
			Value(key, GuestNameView(value, buf));
		}
	}

private:
	std::string& m_text;
	size_t       m_start = 0;
};

class ElementReader {
public:
	static constexpr size_t InlineCap = 20;
	static constexpr size_t Buckets   = 32;
	bool                    ok        = true;

	explicit ElementReader(std::string_view text) {
		if (text == "-") return;
		m_buckets.fill(-1);
		ForEachSplit(text, '/', [&](std::string_view field) {
			const auto colon = field.find(':');
			const auto key   = field.substr(0, colon);
			const auto val   = colon == std::string_view::npos ? std::string_view {} : field.substr(colon + 1);
			if (m_count < InlineCap) {
				const size_t idx = m_count++;
				m_inline[idx]    = {key, val};
				size_t slot      = HashKey(key) & (Buckets - 1u);
				for (;;) {
					const int8_t cur = m_buckets[slot];
					if (cur < 0) {
						m_buckets[slot] = static_cast<int8_t>(idx);
						break;
					}
					if (m_inline[static_cast<size_t>(cur)].first == key) break;
					slot = (slot + 1u) & (Buckets - 1u);
				}
			} else {
				m_overflow.emplace_back(key, val);
			}
			return true;
		});
	}
	[[nodiscard]] std::optional<std::string_view> Find(std::string_view key) const {
		if (m_count == 0) return {};
		size_t slot = HashKey(key) & (Buckets - 1u);
		for (;;) {
			const int8_t idx = m_buckets[slot];
			if (idx < 0) break;
			const auto& [name, value] = m_inline[static_cast<size_t>(idx)];
			if (name.size() == key.size() && name == key) return value;
			slot = (slot + 1u) & (Buckets - 1u);
		}
		for (const auto& [name, value]: m_overflow) {
			if (name == key) return value;
		}
		return {};
	}
	template <class T>
	void Dec(std::string_view key, T& value, T) {
		if (const auto text = Find(key)) {
			uint64_t number = 0;
			ok              = ok && ParseNumber(*text, number);
			value           = static_cast<T>(number);
		}
	}
	template <class T>
	void Hex(std::string_view key, T& value, T) {
		if (const auto text = Find(key)) {
			uint64_t number = 0;
			ok              = ok && ParseNumber(*text, number, 16);
			value           = static_cast<T>(number);
		}
	}
	void Flag(std::string_view key, bool& value, bool def = false) {
		value = Find(key) ? !def : def;
	}
	void Format(std::string_view key, Prospero::BufferFormat& value, Prospero::BufferFormat) {
		if (const auto text = Find(key)) ok = ok && ParseBufferFormat(*text, value);
	}
	void Dimension(std::string_view key, ShaderRecompiler::Decoder::ImageDimension& value,
	               ShaderRecompiler::Decoder::ImageDimension) {
		if (const auto text = Find(key)) ok = ok && ParseDimension(*text, value);
	}
	template <class E>
	void Guest(std::string_view key, E& value, E) {
		if (const auto text = Find(key)) ok = ok && ParseGuest(*text, value);
	}

private:
	using Field = std::pair<std::string_view, std::string_view>;
	std::array<Field, InlineCap> m_inline;
	std::array<int8_t, Buckets>  m_buckets;
	std::vector<Field>           m_overflow;
	size_t                       m_count = 0;
};

template <class V, class BufferType>
requires (std::is_same_v<std::remove_const_t<BufferType>, ResourceSpecialization::Buffer>)
void VisitElement(V& v, BufferType& buffer) {
	const ResourceSpecialization::Buffer base;
	auto& [packed_stride, descriptor_format, descriptor_swizzle, zero_stride_oob, scalar_empty,
	       indirect_root, indirect_mapping_offset, indirect_search_iterations] = buffer;
	v.Dec("st", packed_stride, base.packed_stride);
	v.Format("f", descriptor_format, base.descriptor_format);
	v.Hex("sw", descriptor_swizzle, base.descriptor_swizzle);
	v.Flag("oob", zero_stride_oob, base.zero_stride_oob);
	v.Flag("empty", scalar_empty, base.scalar_empty);
	v.Dec("ir", indirect_root, base.indirect_root);
	v.Dec("im", indirect_mapping_offset, base.indirect_mapping_offset);
	v.Dec("is", indirect_search_iterations, base.indirect_search_iterations);
}

template <class V, class ImageType>
requires (std::is_same_v<std::remove_const_t<ImageType>, ResourceSpecialization::Image>)
void VisitElement(V& v, ImageType& image) {
	const ResourceSpecialization::Image base;
	auto& [numeric_class, dimension, mip_count, conversion_format, shader_swizzle, srgb_decode,
	       indirect_root, indirect_mapping_offset, indirect_search_iterations, table,
	       table_capacity, table_mapping_offset, table_entry_mask, cube, skip_degamma, fmask,
	       heap, bc5_storage_write] = image;
	v.Guest("n", numeric_class, base.numeric_class);
	v.Dimension("d", dimension, base.dimension);
	v.Dec("m", mip_count, base.mip_count);
	v.Format("cf", conversion_format, base.conversion_format);
	v.Hex("sw", shader_swizzle, base.shader_swizzle);
	v.Format("sd", srgb_decode, base.srgb_decode);
	v.Dec("ir", indirect_root, base.indirect_root);
	v.Dec("im", indirect_mapping_offset, base.indirect_mapping_offset);
	v.Dec("is", indirect_search_iterations, base.indirect_search_iterations);
	v.Dec("t", table, base.table);
	v.Dec("tc", table_capacity, base.table_capacity);
	v.Dec("tm", table_mapping_offset, base.table_mapping_offset);
	v.Hex("te", table_entry_mask, base.table_entry_mask);
	v.Flag("cube", cube, base.cube);
	v.Flag("dg", skip_degamma, base.skip_degamma);
	v.Flag("fmask", fmask, base.fmask);
	v.Flag("heap", heap, base.heap);
	v.Flag("bc5w", bc5_storage_write, base.bc5_storage_write);
}

template <class V, class SamplerType>
requires (std::is_same_v<std::remove_const_t<SamplerType>, ResourceSpecialization::Sampler>)
void VisitElement(V& v, SamplerType& sampler) {
	const ResourceSpecialization::Sampler base;
	auto& [indirect_root, indirect_mapping_offset, indirect_search_iterations] = sampler;
	v.Dec("ir", indirect_root, base.indirect_root);
	v.Dec("im", indirect_mapping_offset, base.indirect_mapping_offset);
	v.Dec("is", indirect_search_iterations, base.indirect_search_iterations);
}

template <class Element>
void WriteElements(TextWriter& w, std::string_view key, const std::vector<Element>& elements) {
	if (elements.empty()) return;
	auto& out = w.Text();
	w.AppendKeyPrefix(key);
	for (size_t i = 0; i < elements.size(); i++) {
		if (i > 0) out += ',';
		const size_t  start = out.size();
		ElementWriter writer(out);
		VisitElement(writer, elements[i]);
		if (out.size() == start) out += '-';
	}
}

template <class Element>
void ReadElements(TextReader& r, std::string_view key, std::vector<Element>& elements) {
	const auto text = r.Find(key);
	if (!text) return;
#if defined(ANYPS5_KYTY)
	constexpr size_t limit = std::is_same_v<Element, ResourceSpecialization::Image>
	                             ? DescriptorHeap::MaxSampledImages : 16384;
#else
	constexpr size_t limit = 4096;
#endif
	const auto commas = std::ranges::count(*text, ',');
	if (!r.ok || commas >= static_cast<ptrdiff_t>(limit)) {
		r.ok = false;
		return;
	}
	elements.assign(static_cast<size_t>(commas) + 1u, Element {});
	size_t i = 0;
	ForEachSplit(*text, ',', [&](std::string_view part) {
		ElementReader reader(part);
		VisitElement(reader, elements[i++]);
		r.ok = reader.ok;
		return r.ok;
	});
}

constexpr size_t MaxFunctionCodeWords = 1u << 16u;

ManifestModule DefaultModule(ShaderType stage) {
	ManifestModule module {.stage = stage};
	if (stage == ShaderType::Pixel) {
		module.input.emplace<ShaderPixelInputInfo>();
	} else if (stage == ShaderType::Compute) {
		module.input.emplace<ShaderComputeInputInfo>();
	} else {
		module.input.emplace<ShaderVertexInputInfo>().logical_stage = stage;
	}
	NormalizeManifestInput(module);
	return module;
}

const ManifestModule& DefaultModuleRef(ShaderType stage) {
	static const std::array<ManifestModule, 8> table {
	    DefaultModule(ShaderType::Unknown),
	    DefaultModule(ShaderType::Vertex),
	    DefaultModule(ShaderType::Pixel),
	    DefaultModule(ShaderType::Compute),
	    DefaultModule(ShaderType::Mesh),
	    DefaultModule(ShaderType::Local),
	    DefaultModule(ShaderType::TessellationControl),
	    DefaultModule(ShaderType::TessellationEvaluation),
	};
	const size_t index = static_cast<size_t>(stage);
	if (index < table.size()) return table[index];
	static const ManifestModule fallback = DefaultModule(ShaderType::Unknown);
	return fallback;
}

void NormalizeModuleFields(ShaderType stage, uint32_t& push_data_cursor,
                           decltype(ManifestModule::input)& input) {
	if (stage != ShaderType::Compute) {
		push_data_cursor = ShaderRecompiler::IR::PushData::GraphicsStageCursor(stage);
	}
	if (auto* vertex = std::get_if<ShaderVertexInputInfo>(&input)) {
		for (int i = 0; i < vertex->resources_num; i++) {
			vertex->resources[i].UpdateAddress48(0);
		}
		for (int i = 0; i < vertex->buffers_num; i++) {
			vertex->buffers[i].addr = 0;
		}
		if (stage == ShaderType::Mesh) {
			vertex->mesh.host_subgroup_size = 0;
		}
		std::ranges::fill(vertex->clip_space.half_extent, 0.0f);
		if (stage == ShaderType::Vertex || stage == ShaderType::Local) vertex->indirect_draw = false;
		vertex->stage = {};
	} else if (auto* pixel = std::get_if<ShaderPixelInputInfo>(&input)) {
		pixel->parameter_mode = ShaderPixelParameterKeyMode(*pixel);
		for (uint32_t index = 0; index < pixel->target_export_mapping.size(); index++) {
			if (ShaderPixelExportMappingIsData(*pixel, index)) pixel->target_export_mapping[index] = {};
		}
		pixel->stage = {};
	} else {
		auto& compute                      = std::get<ShaderComputeInputInfo>(input);
		compute.host_subgroup_size         = 0;
		compute.async_compute              = false;
		compute.lds_storage                = false;
		compute.dispatch_thread_dimensions = false;
		compute.dispatch_indirect_threads  = false;
		push_data_cursor                   = 0;
		std::ranges::fill(compute.dispatch_threads_num, 0u);
		std::ranges::fill(compute.workgroup_counts, 0u);
		compute.indirect_args_address = 0;
		compute.stage                 = {};
	}
}

std::string ModuleTextNormalized(const ManifestModule& module) {
	const auto& base             = DefaultModuleRef(module.stage);
	uint32_t    push_data_cursor = module.push_data_cursor;
	auto        input            = module.input;
	NormalizeModuleFields(module.stage, push_data_cursor, input);
	std::string text;
	text.reserve(512);
	text += StageName(module.stage);
	TextWriter w(text);
	w.HexFixed("code", module.code_hash, 16);
	if (module.back_hash != 0) w.HexFixed("back", module.back_hash, 16);
	w.Dec("ud", module.user_data_count, 0u);
	w.Dec("cur", push_data_cursor, 0u);
	w.Flag("rb", module.runtime_buffers);
	w.Flag("rs", module.runtime_samplers);
	w.Flag("gg", module.generic_graphics);
	if (auto* vertex = std::get_if<ShaderVertexInputInfo>(&input)) {
		VisitVertexInput(w, *vertex, std::get<ShaderVertexInputInfo>(base.input));
	} else if (auto* pixel = std::get_if<ShaderPixelInputInfo>(&input)) {
		VisitPixelInput(w, *pixel, std::get<ShaderPixelInputInfo>(base.input));
	} else {
		VisitComputeInput(w, std::get<ShaderComputeInputInfo>(input),
		                  std::get<ShaderComputeInputInfo>(base.input));
	}
	const auto& [buffers, images, samplers] = module.specialization;
	WriteElements(w, "sb", buffers);
	WriteElements(w, "si", images);
	WriteElements(w, "ss", samplers);
	if (!module.function_code.empty()) {
		text.reserve(text.size() + 4u + module.function_code.size() * 8u);
		w.AppendKeyPrefix("fn");
		for (const auto word: module.function_code) {
			AppendHexFixed(text, word, 8);
		}
	}
	return text;
}

std::string ModuleId(std::string_view text) {
	std::string id(12, '0');
	uint64_t    hash = XXH3_64bits(text.data(), text.size()) >> 16u;
	for (size_t i = 12; i-- > 0;) {
		id[i] = HexDigits[hash & 0xfu];
		hash >>= 4u;
	}
	return id;
}

bool ReadModule(std::span<const std::string_view> tokens, ManifestModule& module) {
	ShaderType stage = ShaderType::Unknown;
	if (tokens.empty() || !ParseStage(tokens[0], stage)) return false;
	module = DefaultModuleRef(stage);
	TextReader r(tokens.subspan(1));
	const auto code = r.Find("code");
	r.ok            = code && ParseNumber(*code, module.code_hash, 16) && module.code_hash != 0;
	if (const auto back = r.Find("back")) r.ok = r.ok && ParseNumber(*back, module.back_hash, 16);
	r.Dec("ud", module.user_data_count, 0u);
	uint32_t cursor = 0;
	r.Dec("cur", cursor, 0u);
	if (stage == ShaderType::Compute) module.push_data_cursor = cursor;
	r.Flag("rb", module.runtime_buffers);
	r.Flag("rs", module.runtime_samplers);
	r.Flag("gg", module.generic_graphics);
	if (module.generic_graphics && (module.runtime_buffers || (module.runtime_samplers && stage != ShaderType::Pixel) ||
	    (stage != ShaderType::Vertex && stage != ShaderType::Pixel && stage != ShaderType::Mesh))) return false;
	if (auto* vertex = std::get_if<ShaderVertexInputInfo>(&module.input)) {
		VisitVertexInput(r, *vertex, *vertex);
	} else if (auto* pixel = std::get_if<ShaderPixelInputInfo>(&module.input)) {
		VisitPixelInput(r, *pixel, *pixel);
	} else {
		auto& compute = std::get<ShaderComputeInputInfo>(module.input);
		VisitComputeInput(r, compute, compute);
		compute.async_compute = false;
	}
	auto& [buffers, images, samplers] = module.specialization;
	ReadElements(r, "sb", buffers);
	for (auto& buffer: buffers) {
		if (ShaderRecompiler::IR::HasRuntimeStride(buffer.packed_stride) &&
		    buffer.indirect_root == ResourceSpecialization::Buffer {}.indirect_root) {
			buffer.packed_stride = ShaderRecompiler::IR::RuntimeStrideKey(buffer.packed_stride);
		}
	}
	ReadElements(r, "si", images);
	ShaderRecompiler::IR::OrderDenseCandidates(module.specialization);
	if (stage == ShaderType::Compute) {
		ShaderRecompiler::IR::NormalizeComputeTableMappings(module.specialization);
	}
	ReadElements(r, "ss", samplers);
	if (module.generic_graphics && (!buffers.empty() || !images.empty() || !samplers.empty())) return false;
	if (const auto words = r.Find("fn")) {
		if (stage != ShaderType::Compute || words->empty() || words->size() % 8u != 0 ||
		    words->size() / 8u > MaxFunctionCodeWords) return false;
		module.function_code.resize(words->size() / 8u);
		for (size_t i = 0; i < module.function_code.size(); i++) {
			uint64_t word = 0;
			if (!ParseNumber(words->substr(i * 8u, 8u), word, 16)) return false;
			module.function_code[i] = static_cast<uint32_t>(word);
		}
	}
	return r.ok && module.user_data_count <= ShaderParams {}.user_data.size();
}

constexpr std::array<std::string_view, 4> PipelineStageKeys {"v", "h", "d", "p"};
constexpr std::array<std::string_view, 4> FloatModeKeys {"fv", "fh", "fd", "fp"};
constexpr std::array<std::string_view, 8> ColorKeys {"c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"};
constexpr std::array<std::string_view, 8> MaskKeys {"m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7"};
constexpr std::array<std::string_view, 8> BlendKeys {"b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7"};
static_assert(RENDER_COLOR_ATTACHMENTS_MAX <= ColorKeys.size());

std::string PipelineText(const ManifestPipeline&      pipeline,
                         std::span<const std::string> module_ids) {
	[[maybe_unused]] const auto& [rendering_fields_a, rendering_fields_b, rendering_fields_c,
	                              rendering_fields_d] = pipeline.key.rendering;
	[[maybe_unused]] const auto& [input_fields_a, input_fields_b, input_fields_c, input_fields_d] =
	    pipeline.key.vertex_input;
#if defined(ANYPS5_KYTY)
	[[maybe_unused]] const auto& [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15,
	                              s16, s17, s18, s19, s20, s21, s22] = pipeline.key.static_params;
#else
	[[maybe_unused]] const auto& [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15,
	                              s16, s17, s18, s19, s20, s21] = pipeline.key.static_params;
#endif
	std::string text;
	text.reserve(256);
	text += 'P';
	TextWriter  w(text);
	std::string vk_fallback;
	char        vk_buf[32];
	for (size_t i = 0; i < PipelineStageKeys.size(); i++) {
		if (pipeline.stages[i] != ManifestPipeline::NoStage) {
			w.Value(PipelineStageKeys[i], module_ids[pipeline.stages[i]]);
		}
	}
	for (size_t i = 0; i < PipelineStageKeys.size(); i++) {
		const auto& mode = pipeline.float_modes[i];
		if (pipeline.stages[i] != ManifestPipeline::NoStage && mode.recorded) {
			w.AppendKeyPrefix(FloatModeKeys[i]);
			AppendHex(text, mode.float_mode);
			text += '.';
			text += mode.ieee ? '1' : '0';
			text += '.';
			text += mode.dx10_clamp ? '1' : '0';
		}
	}
	const bool plain                     = pipeline.plain_pixel;
	const bool pre_rasterization_library = pipeline.pre_rasterization_library;
	w.Flag("plain", plain);
	w.Flag("prlib", pre_rasterization_library);
	const auto& rendering = pipeline.key.rendering;
	const uint32_t count  = rendering.color_count;
	w.Dec("cc", count, 0u);
	for (uint32_t i = 0; i < RENDER_COLOR_ATTACHMENTS_MAX; i++) {
		if (rendering.color_formats[i] != vk::Format::eUndefined) {
			w.Value(ColorKeys[i], VkNameView(rendering.color_formats[i], vk_buf, vk_fallback));
		}
	}
	if (rendering.depth_format != vk::Format::eUndefined) {
		w.Value("depth", VkNameView(rendering.depth_format, vk_buf, vk_fallback));
	}
	if (rendering.stencil_format == rendering.depth_format &&
	    rendering.depth_format != vk::Format::eUndefined) {
		text += " stencil";
	} else if (rendering.stencil_format != vk::Format::eUndefined) {
		w.Value("stencil", VkNameView(rendering.stencil_format, vk_buf, vk_fallback));
	}
	const auto& s = pipeline.key.static_params;
	for (uint32_t i = 0; i < RENDER_COLOR_ATTACHMENTS_MAX; i++) {
		const uint32_t mask = s.color_mask[i];
		w.Hex(MaskKeys[i], mask, 0u);
		const uint32_t blend[] = {s.blend_enable[i] ? 1u : 0u,
		                          s.color_srcblend[i],
		                          s.color_comb_fcn[i],
		                          s.color_destblend[i],
		                          s.separate_alpha_blend[i] ? 1u : 0u,
		                          s.alpha_srcblend[i],
		                          s.alpha_comb_fcn[i],
		                          s.alpha_destblend[i]};
		auto           used    = std::size(blend);
		while (used > 0 && blend[used - 1] == 0)
			used--;
		if (used > 0) {
			w.AppendKeyPrefix(BlendKeys[i]);
			for (size_t j = 0; j < used; j++) {
				if (j > 0) text += '.';
				AppendDecimal(text, static_cast<uint64_t>(blend[j]));
			}
		}
	}
	const bool negative_one_to_one = s.negative_one_to_one;
	const bool depth_clip          = s.depth_clip_enable;
	const bool restart             = s.primitive_restart_enable;
	const bool sample_shading      = s.sample_shading_enable;
	const bool alpha_to_coverage   = s.alpha_to_coverage_enable;
	const bool provoking_last      = s.provoking_vtx_last;
	w.Flag("neg", negative_one_to_one);
	w.Flag("noclip", depth_clip, true);
	w.Flag("restart", restart);
	w.Flag("sshade", sample_shading);
	w.Flag("a2c", alpha_to_coverage);
	w.Flag("pvlast", provoking_last);
#if defined(ANYPS5_KYTY)
	const bool merged_hull = s.merged_hull != 0;
	w.Flag("mhull", merged_hull);
#endif
	if (s.topology != PipelineStaticParameters {}.topology) {
		w.Value("topo", VkNameView(s.topology, vk_buf, vk_fallback));
	}
	const uint32_t control_points   = s.patch_control_points;
	const uint32_t samples          = s.samples;
	const uint32_t mesh_layer_base  = s.mesh_layer_base;
	const uint32_t mesh_layer_count = s.mesh_layer_count;
	w.Dec("pcp", control_points, 0u);
	w.Dec("ms", samples, 1u);
	w.Dec("mlb", mesh_layer_base, 0u);
	w.Dec("mlc", mesh_layer_count, 0u);
	if (s.polygon_mode != vk::PolygonMode::eFill) {
		w.Value("poly", VkNameView(s.polygon_mode, vk_buf, vk_fallback));
	}
	return text;
}

bool ReadPipeline(std::span<const std::string_view>                     tokens,
                  const std::unordered_map<std::string_view, uint32_t>& modules,
                  ManifestPipeline&                                     pipeline) {
	pipeline = {};
	TextReader r(tokens);
	for (size_t i = 0; i < PipelineStageKeys.size(); i++) {
		if (const auto id = r.Find(PipelineStageKeys[i])) {
			const auto found = modules.find(*id);
			if (found == modules.end()) return false;
			pipeline.stages[i] = found->second;
		}
	}
	for (size_t i = 0; i < PipelineStageKeys.size(); i++) {
		const auto text = r.Find(FloatModeKeys[i]);
		if (!text) continue;
		uint64_t values[3] {};
		size_t   part_idx = 0;
		ForEachSplit(*text, '.', [&](std::string_view part) {
			if (!r.ok) return false;
			if (part_idx >= 3) {
				part_idx++;
				r.ok = false;
				return false;
			}
			r.ok = part_idx == 0 ? (ParseNumber(part, values[0], 16) && values[0] <= UINT8_MAX)
			                     : (ParseNumber(part, values[part_idx]) && values[part_idx] <= 1);
			part_idx++;
			return r.ok;
		});
		r.ok                    = r.ok && pipeline.stages[i] != ManifestPipeline::NoStage && part_idx == 3;
		pipeline.float_modes[i] = {.float_mode = static_cast<uint8_t>(values[0]),
		                           .ieee       = values[1] != 0,
		                           .dx10_clamp = values[2] != 0,
		                           .recorded   = true};
	}
	r.Flag("plain", pipeline.plain_pixel);
	r.Flag("prlib", pipeline.pre_rasterization_library);
	auto&    rendering = pipeline.key.rendering;
	uint32_t count     = 0;
	r.Dec("cc", count, 0u);
	r.ok                  = r.ok && count <= RENDER_COLOR_ATTACHMENTS_MAX;
	rendering.color_count = count;
	const auto format     = [&](std::string_view key, vk::Format& value) {
		if (const auto text = r.Find(key)) {
			vk::Format parsed = vk::Format::eUndefined;
			r.ok              = r.ok && ParseVk(*text, parsed);
			value             = parsed;
		}
	};
	auto& s = pipeline.key.static_params;
	for (uint32_t i = 0; i < RENDER_COLOR_ATTACHMENTS_MAX; i++) {
		vk::Format color = vk::Format::eUndefined;
		format(ColorKeys[i], color);
		rendering.color_formats[i] = color;
		uint32_t mask              = 0;
		r.Hex(MaskKeys[i], mask, 0u);
		s.color_mask[i] = mask;
		if (const auto text = r.Find(BlendKeys[i])) {
			uint64_t blend[8] {};
			size_t   part_idx = 0;
			ForEachSplit(*text, '.', [&](std::string_view part) {
				if (!r.ok) return false;
				if (part_idx >= 8) {
					r.ok = false;
					return false;
				}
				r.ok = ParseNumber(part, blend[part_idx++]);
				return r.ok;
			});
			s.blend_enable[i]         = blend[0] != 0;
			s.color_srcblend[i]       = static_cast<uint8_t>(blend[1]);
			s.color_comb_fcn[i]       = static_cast<uint8_t>(blend[2]);
			s.color_destblend[i]      = static_cast<uint8_t>(blend[3]);
			s.separate_alpha_blend[i] = blend[4] != 0;
			s.alpha_srcblend[i]       = static_cast<uint8_t>(blend[5]);
			s.alpha_comb_fcn[i]       = static_cast<uint8_t>(blend[6]);
			s.alpha_destblend[i]      = static_cast<uint8_t>(blend[7]);
		}
	}
	vk::Format depth   = vk::Format::eUndefined;
	vk::Format stencil = vk::Format::eUndefined;
	format("depth", depth);
	if (const auto text = r.Find("stencil"); text && text->empty()) {
		stencil = depth;
	} else {
		format("stencil", stencil);
	}
	rendering.depth_format   = depth;
	rendering.stencil_format = stencil;
	bool flag                = false;
	r.Flag("neg", flag);
	s.negative_one_to_one = flag;
	r.Flag("noclip", flag, true);
#if defined(ANYPS5_KYTY)
	s.depth_clip_enable = flag || DynamicDepthClip();
#else
	s.depth_clip_enable = flag;
#endif
	r.Flag("restart", flag);
	s.primitive_restart_enable = flag;
	r.Flag("sshade", flag);
	s.sample_shading_enable = flag;
	r.Flag("a2c", flag);
	s.alpha_to_coverage_enable = flag;
	r.Flag("pvlast", flag);
	s.provoking_vtx_last = flag;
#if defined(ANYPS5_KYTY)
	r.Flag("mhull", flag);
	s.merged_hull = flag ? 1u : 0u;
#endif
	if (const auto text = r.Find("topo")) {
		vk::PrimitiveTopology topology {};
		r.ok       = r.ok && ParseVk(*text, topology);
		s.topology = topology;
	}
	uint32_t control_points   = 0;
	uint32_t samples          = 1;
	uint32_t mesh_layer_base  = 0;
	uint32_t mesh_layer_count = 0;
	r.Dec("pcp", control_points, 0u);
	r.Dec("ms", samples, 1u);
	r.Dec("mlb", mesh_layer_base, 0u);
	r.Dec("mlc", mesh_layer_count, 0u);
	s.patch_control_points = control_points;
	s.samples              = samples;
	s.mesh_layer_base      = mesh_layer_base;
	s.mesh_layer_count     = mesh_layer_count;
	if (const auto text = r.Find("poly")) {
		vk::PolygonMode mode {};
		r.ok           = r.ok && ParseVk(*text, mode);
		s.polygon_mode = mode;
	}
	return r.ok;
}

std::string PipelineLinkError(const ManifestPipeline&         pipeline,
                              std::span<const ManifestModule> modules) {
	std::array<ShaderType, 4> stages {};
	for (size_t i = 0; i < stages.size(); i++) {
		stages[i] = pipeline.stages[i] == ManifestPipeline::NoStage
		                ? ShaderType::Unknown
		                : modules[pipeline.stages[i]].stage;
	}
	const bool tessellation = stages[0] == ShaderType::Local;
	const bool mesh         = stages[0] == ShaderType::Mesh;
	const bool linked       = tessellation ? stages[1] == ShaderType::TessellationControl &&
	                                       stages[2] == ShaderType::TessellationEvaluation
	                                       : (stages[0] == ShaderType::Vertex || mesh) &&
	                                       stages[1] == ShaderType::Unknown &&
	                                       stages[2] == ShaderType::Unknown;
	if (!linked || (stages[3] != ShaderType::Unknown && stages[3] != ShaderType::Pixel)) {
		std::string names;
		for (const auto stage: stages) {
			const auto name = StageName(stage);
			names += fmt::format("{}{}", names.empty() ? "" : ",", name.empty() ? "-" : name);
		}
		return fmt::format("stages {}", names);
	}
	const auto&    vertex     = std::get<ShaderVertexInputInfo>(modules[pipeline.stages[0]].input);
	const auto&    input      = pipeline.key.vertex_input;
	const uint32_t attributes = input.attribute_count;
	const uint32_t bindings   = input.binding_count;
	const uint32_t expected   = mesh ? 0u : static_cast<uint32_t>(vertex.resources_num);
	if (attributes != expected || (mesh && bindings != 0)) {
		return fmt::format("{} vertex attributes for a {} stage that reads {}", attributes,
		                   StageName(stages[0]), expected);
	}
	for (uint32_t i = 0; i < attributes; i++) {
		const uint32_t binding = input.attributes[i].binding;
		if (binding >= bindings) {
			return fmt::format("vertex attribute {} reads binding {} of {}", i, binding, bindings);
		}
	}
	const auto&    s        = pipeline.key.static_params;
	const auto     topology = s.topology;
	const uint32_t points   = s.patch_control_points;
	const uint32_t drawn    = tessellation ? vertex.tess.input_control_points
	                          : !mesh && topology == vk::PrimitiveTopology::ePatchList ? 3u
	                                                                                   : 0u;
	if (points != drawn ||
	    (tessellation && (points == 0 || topology != vk::PrimitiveTopology::ePatchList))) {
		return fmt::format("patches of {} points where its draws have {}", points, drawn);
	}
#if defined(ANYPS5_KYTY)
	if (const uint32_t merged = s.merged_hull; merged != (tessellation && vertex.tess.merged_hull == 1u ? 1u : 0u)) {
		return fmt::format("a {} hull key where its stages are {}", merged != 0 ? "merged" : "split",
		                   merged != 0 ? "split" : "merged");
	}
#endif
	if ((s.mesh_layer_base != 0u || s.mesh_layer_count != 0u) && (!mesh || s.mesh_layer_count == 0u)) {
		return fmt::format("mesh layer window {}+{} on a {} pipeline", s.mesh_layer_base,
		                   s.mesh_layer_count, StageName(stages[0]));
	}
	return {};
}

std::string LayoutText(uint64_t key, ShaderTessellationInputInfo layout) {
	std::string text;
	text.reserve(96);
	text += "T ";
	AppendHexFixed(text, key, 16);
	TextWriter w(text);
#if defined(ANYPS5_KYTY)
	auto& [input_control_points, output_control_points, ls_stride, hs_stride, patch_base,
	       patch_size, domain, partitioning, output_topology, merged_hull] = layout;
	w.Dec("mh", merged_hull, 0u);
#else
	auto& [input_control_points, output_control_points, ls_stride, hs_stride, patch_base,
	       patch_size, domain, partitioning, output_topology] = layout;
#endif
	w.Dec("icp", input_control_points, 0u);
	w.Dec("ocp", output_control_points, 0u);
	w.Dec("ls", ls_stride, 0u);
	w.Dec("hs", hs_stride, 0u);
	w.Dec("pb", patch_base, 0u);
	w.Dec("psize", patch_size, 0u);
	w.Dec("domain", domain, 0u);
	w.Dec("part", partitioning, 0u);
	w.Dec("topo", output_topology, 0u);
	return text;
}

bool ReadLayout(std::span<const std::string_view>                 tokens,
                std::pair<uint64_t, ShaderTessellationInputInfo>& entry) {
	if (tokens.empty() || !ParseNumber(tokens[0], entry.first, 16)) return false;
	TextReader r(tokens.subspan(1));
#if defined(ANYPS5_KYTY)
	auto& [input_control_points, output_control_points, ls_stride, hs_stride, patch_base,
	       patch_size, domain, partitioning, output_topology, merged_hull] = entry.second;
	r.Dec("mh", merged_hull, 0u);
#else
	auto& [input_control_points, output_control_points, ls_stride, hs_stride, patch_base,
	       patch_size, domain, partitioning, output_topology] = entry.second;
#endif
	r.Dec("icp", input_control_points, 0u);
	r.Dec("ocp", output_control_points, 0u);
	r.Dec("ls", ls_stride, 0u);
	r.Dec("hs", hs_stride, 0u);
	r.Dec("pb", patch_base, 0u);
	r.Dec("psize", patch_size, 0u);
	r.Dec("domain", domain, 0u);
	r.Dec("part", partitioning, 0u);
	r.Dec("topo", output_topology, 0u);
	return r.ok;
}

}

void NormalizeManifestInput(ManifestModule& module) {
	NormalizeModuleFields(module.stage, module.push_data_cursor, module.input);
}

namespace {

uint64_t ManifestGenericModuleIdentity(const ManifestModule&     module,
                                       std::span<const uint32_t> static_state) {
	static const ResourceSpecialization EmptySpec {};
	HashBuffer                          writer;
	auto                                stage = static_cast<uint8_t>(module.stage);
	auto                                cursor = ShaderRecompiler::IR::PushData::GraphicsStageCursor(module.stage);
	auto                                code_hash = module.code_hash;
	auto                                back_hash = module.back_hash;
	auto                                user_data = module.user_data_count;
	IoAll(writer, stage, code_hash, back_hash, user_data, cursor, EmptySpec);
	uint8_t modes = static_cast<uint8_t>(1u << 2u);
	Io(writer, modes);
	writer.Raw(static_state.data(), static_state.size_bytes());
	return writer.Digest();
}

uint64_t ManifestPipelineIdentityWithStages(const ManifestPipeline&        pipeline,
                                            const std::array<uint32_t, 4>& stages) {
	static_assert(offsetof(GraphicsPipelineKey, stage_ids) == 0);
	static constexpr std::array<uint64_t, 4> ZeroStages {};
	HashBuffer                               writer;
	auto                                     stages_copy = stages;
	auto                                     plain       = pipeline.plain_pixel;
	IoAll(writer, stages_copy, plain);
	writer.Raw(ZeroStages.data(), sizeof(ZeroStages));
	writer.Raw(reinterpret_cast<const uint8_t*>(&pipeline.key) + sizeof(pipeline.key.stage_ids),
	           sizeof(pipeline.key) - sizeof(pipeline.key.stage_ids));
	if (pipeline.pre_rasterization_library) writer.Raw("prlib", 5);
	return writer.Digest();
}

}

uint64_t ManifestModuleIdentity(const ManifestModule&     module,
                                std::span<const uint32_t> static_state) {
	HashBuffer writer;
	auto       stage     = static_cast<uint8_t>(module.stage);
	auto       code_hash = module.code_hash;
	auto       back_hash = module.back_hash;
	auto       user_data = module.user_data_count;
	auto       cursor    = module.push_data_cursor;
	IoAll(writer, stage, code_hash, back_hash, user_data, cursor, module.specialization);
	uint8_t modes = static_cast<uint8_t>(uint32_t(module.runtime_samplers) | (uint32_t(module.runtime_buffers) << 1u) |
	                                     (uint32_t(module.generic_graphics) << 2u));
	if (modes != 0) Io(writer, modes);
	writer.Raw(static_state.data(), static_state.size_bytes());
	if (!module.function_code.empty()) {
		auto linked = XXH3_64bits(module.function_code.data(), module.function_code.size() * sizeof(uint32_t));
		Io(writer, linked);
	}
	return writer.Digest();
}

ManifestFloatModes ReadManifestFloatModes(const HW::Shader&             shaders,
                                          const std::array<uint64_t, 4>& stage_ids) {
	const auto read = [](const auto& rsrc1) {
		return ManifestFloatMode {.float_mode = rsrc1.float_mode,
		                          .ieee       = rsrc1.ieee_mode,
		                          .dx10_clamp = rsrc1.dx10_clamp,
		                          .recorded   = true};
	};
	const auto&              vs           = shaders.GetVs();
	const bool               tessellation = stage_ids[1] != 0;
	const ManifestFloatModes registers {
	    tessellation ? read(vs.hs_regs.rsrc1) : read(vs.gs_regs.rsrc1), read(vs.hs_regs.rsrc1),
	    read(vs.gs_regs.rsrc1), read(shaders.GetPs().ps_regs.rsrc1)};
	ManifestFloatModes modes {};
	for (size_t i = 0; i < modes.size(); i++) {
		if (stage_ids[i] != 0) {
			modes[i] = registers[i];
		}
	}
	return modes;
}

uint64_t ManifestPipelineIdentity(const ManifestPipeline& pipeline) {
	return ManifestPipelineIdentityWithStages(pipeline, pipeline.stages);
}

std::vector<uint8_t> SaveManifest(const PipelineManifest& manifest) {
	(void)DefaultModuleRef(ShaderType::Vertex);
	(void)DefaultModuleRef(ShaderType::Vertex);
	(void)GetVkTable<vk::Format>();
	(void)GetVkTable<vk::PrimitiveTopology>();
	(void)GetVkTable<vk::PolygonMode>();
	(void)GetBufferFormatTable();
	(void)GetDimensionTable();
	struct ModuleLine {
		uint64_t    code = 0;
		uint64_t    back = 0;
		std::string id;
		std::string text;
	};
	std::vector<ModuleLine>  modules;
	std::vector<std::string> ids(manifest.modules.size());
	modules.reserve(manifest.modules.size());
	for (size_t i = 0; i < manifest.modules.size(); i++) {
		const auto& module = manifest.modules[i];
		auto        text   = ModuleTextNormalized(module);
		ids[i]             = ModuleId(text);
		modules.push_back({module.code_hash, module.back_hash, ids[i], std::move(text)});
	}
	std::ranges::sort(modules, {}, [](const ModuleLine& line) {
		return std::tie(line.code, line.back, line.id);
	});
	const auto same_modules = std::ranges::unique(modules, {}, &ModuleLine::id);
	modules.erase(same_modules.begin(), same_modules.end());
	std::vector<std::string> pipelines;
	pipelines.reserve(manifest.pipelines.size());
	for (const auto& pipeline: manifest.pipelines) {
		pipelines.push_back(PipelineText(pipeline, ids));
	}
	std::ranges::sort(pipelines);
	const auto same_pipelines = std::ranges::unique(pipelines);
	pipelines.erase(same_pipelines.begin(), same_pipelines.end());
	auto layouts = manifest.tessellation_layouts;
	std::ranges::sort(layouts, {}, &std::pair<uint64_t, ShaderTessellationInputInfo>::first);
	const auto same_layouts =
	    std::ranges::unique(layouts, {}, &std::pair<uint64_t, ShaderTessellationInputInfo>::first);
	layouts.erase(same_layouts.begin(), same_layouts.end());

	std::string header(ManifestHeader);
	AppendDecimal(header, static_cast<uint64_t>(ManifestFormat));
	header += '\n';

	std::vector<std::string> layout_lines;
	layout_lines.reserve(layouts.size());
	size_t total_size = header.size();
	for (const auto& module: modules) {
		total_size += 4u + module.id.size() + module.text.size();
	}
	for (const auto& pipeline: pipelines) {
		total_size += pipeline.size() + 1u;
	}
	for (const auto& [key, layout]: layouts) {
		layout_lines.push_back(LayoutText(key, layout));
		total_size += layout_lines.back().size() + 1u;
	}

	std::vector<uint8_t> out(total_size);
	char*                dst = reinterpret_cast<char*>(out.data());
	const auto append_str    = [&](std::string_view s) {
		if (!s.empty()) {
			std::memcpy(dst, s.data(), s.size());
			dst += s.size();
		}
	};
	append_str(header);
	for (const auto& module: modules) {
		dst[0] = 'M';
		dst[1] = ' ';
		dst += 2;
		append_str(module.id);
		*dst++ = ' ';
		append_str(module.text);
		*dst++ = '\n';
	}
	for (const auto& pipeline: pipelines) {
		append_str(pipeline);
		*dst++ = '\n';
	}
	for (const auto& line: layout_lines) {
		append_str(line);
		*dst++ = '\n';
	}
	return out;
}

bool LoadManifest(std::span<const uint8_t> bytes, PipelineManifest& manifest, uint32_t* skipped,
                  std::vector<std::string>* unlinked) {
	manifest               = {};
	uint32_t   bad         = 0;
	const auto set_skipped = [&] {
		if (skipped != nullptr) *skipped = bad;
	};
	const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
	std::vector<std::string_view> module_lines;
	std::vector<std::string_view> other_lines;
	module_lines.reserve(bytes.size() / 512u + 16u);
	other_lines.reserve(bytes.size() / 512u + 16u);
	bool header_checked = false;
	for (size_t start = 0; start < text.size();) {
		const auto end = text.find('\n', start);
		if (end == std::string_view::npos) {
			bad++;
			break;
		}
		auto line = text.substr(start, end - start);
		start     = end + 1;
		if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
		if (!header_checked) {
			if (line.empty()) continue;
			uint64_t format = 0;
			if (!line.starts_with(ManifestHeader) ||
			    !ParseNumber(line.substr(ManifestHeader.size()), format) ||
			    format != ManifestFormat) {
				set_skipped();
				return false;
			}
			header_checked = true;
			continue;
		}
		if (line.starts_with("M ")) {
			module_lines.push_back(line);
		} else if (line.starts_with("P ") || line.starts_with("T ")) {
			other_lines.push_back(line);
		}
	}
	if (!header_checked) {
		set_skipped();
		return false;
	}
	(void)DefaultModuleRef(ShaderType::Vertex);
	(void)GetVkTable<vk::Format>();
	(void)GetVkTable<vk::PrimitiveTopology>();
	(void)GetVkTable<vk::PolygonMode>();
	(void)GetBufferFormatTable();
	(void)GetDimensionTable();
	(void)GetGuestTable<Prospero::TextureNumericClass>();
	(void)GetGuestTable<ShaderPixelParameterMode>();
	(void)GetGuestTable<ShaderAlphaBlendSource>();
	const auto tokenize = [](std::string_view line, std::array<std::string_view, 128>& inline_tokens,
	                         std::vector<std::string_view>& overflow_tokens, size_t& count) {
		count = 0;
		overflow_tokens.clear();
		ForEachSplit(line, ' ', [&](std::string_view token) {
			if (token.empty()) return true;
			if (overflow_tokens.empty() && count < inline_tokens.size()) {
				inline_tokens[count++] = token;
			} else {
				if (overflow_tokens.empty()) {
					overflow_tokens.assign(inline_tokens.begin(), inline_tokens.end());
				}
				overflow_tokens.push_back(token);
			}
			return true;
		});
	};
	struct ParsedModule {
		std::string_view id;
		ManifestModule   module;
		bool             ok = false;
	};
	std::vector<ParsedModule> parsed_modules(module_lines.size());
	Common::ParallelFor(module_lines.size(), [&](size_t i) {
		std::array<std::string_view, 128> inline_tokens;
		std::vector<std::string_view>     overflow_tokens;
		size_t                            count = 0;
		tokenize(module_lines[i], inline_tokens, overflow_tokens, count);
		const auto tokens = overflow_tokens.empty() ? std::span<const std::string_view>(inline_tokens.data(), count)
		                                            : std::span<const std::string_view>(overflow_tokens);
		if (tokens.size() < 2 || tokens[0] != "M") return;
		parsed_modules[i].id = tokens[1];
		parsed_modules[i].ok = ReadModule(tokens.subspan(2), parsed_modules[i].module);
	});
	std::unordered_map<std::string_view, uint32_t> modules;
	modules.reserve(module_lines.size());
	manifest.modules.reserve(module_lines.size());
	for (auto& item: parsed_modules) {
		if (!item.ok || !modules.emplace(item.id, static_cast<uint32_t>(manifest.modules.size())).second) {
			bad++;
			continue;
		}
		manifest.modules.push_back(std::move(item.module));
	}
	struct ParsedOther {
		enum class Kind : uint8_t { Invalid, Pipeline, Layout };
		Kind                                             kind = Kind::Invalid;
		ManifestPipeline                                 pipeline;
		std::pair<uint64_t, ShaderTessellationInputInfo> layout;
		std::string                                      unlinked_note;
	};
	std::vector<ParsedOther> parsed_other(other_lines.size());
	Common::ParallelFor(other_lines.size(), [&](size_t i) {
		std::array<std::string_view, 128> inline_tokens;
		std::vector<std::string_view>     overflow_tokens;
		size_t                            count = 0;
		tokenize(other_lines[i], inline_tokens, overflow_tokens, count);
		const auto tokens = overflow_tokens.empty() ? std::span<const std::string_view>(inline_tokens.data(), count)
		                                            : std::span<const std::string_view>(overflow_tokens);
		if (tokens.empty()) return;
		if (tokens[0] == "P") {
			ManifestPipeline pipeline;
			if (!ReadPipeline(tokens.subspan(1), modules, pipeline) ||
			    pipeline.stages[0] == ManifestPipeline::NoStage ||
			    (pipeline.plain_pixel && pipeline.stages[3] == ManifestPipeline::NoStage)) {
				return;
			}
			if (auto error = PipelineLinkError(pipeline, manifest.modules); !error.empty()) {
				if (unlinked != nullptr) {
					std::string ids;
					for (const auto token: tokens.subspan(1)) {
						if (std::ranges::any_of(PipelineStageKeys, [&](std::string_view key) {
							    return token.starts_with(key) && token.substr(key.size(), 1) == "=";
						    })) {
							if (!ids.empty()) ids += ' ';
							ids += token;
						}
					}
					parsed_other[i].unlinked_note = fmt::format("{} ({})", ids, error);
				}
				return;
			}
			parsed_other[i].kind     = ParsedOther::Kind::Pipeline;
			parsed_other[i].pipeline = pipeline;
		} else if (tokens[0] == "T") {
			std::pair<uint64_t, ShaderTessellationInputInfo> layout;
			if (ReadLayout(tokens.subspan(1), layout)) {
				parsed_other[i].kind   = ParsedOther::Kind::Layout;
				parsed_other[i].layout = layout;
			}
		}
	});
	manifest.pipelines.reserve(other_lines.size());
	for (auto& item: parsed_other) {
		if (item.kind == ParsedOther::Kind::Pipeline) {
			manifest.pipelines.push_back(item.pipeline);
		} else if (item.kind == ParsedOther::Kind::Layout) {
			manifest.tessellation_layouts.push_back(item.layout);
		} else {
			bad++;
			if (unlinked != nullptr && !item.unlinked_note.empty()) {
				unlinked->push_back(std::move(item.unlinked_note));
			}
		}
	}
	set_skipped();
	return true;
}

std::vector<ComputeRecipeVariant> SynthesizeComputeVariants(const ShaderComputeInputInfo&             base_input,
                                                            const ShaderRecompiler::IR::Program&      program,
                                                            const ShaderRecompiler::IR::ResourcePlan& plan,
                                                            std::span<const ManifestModule>           recorded) {
	std::vector<ComputeRecipeVariant> variants;
	const auto add_variant = [&](const ShaderComputeInputInfo& input,
	                             ShaderRecompiler::IR::ResourceSpecialization shape, bool selections = false) {
		ShaderRecompiler::IR::NormalizeComputeRecipe(plan, shape);
		ShaderRecompiler::IR::ReadStridesAtRunTime(plan, shape);
		if (selections) ShaderRecompiler::IR::AddComputeSelectionForms(plan, shape);
		ShaderRecompiler::IR::PadComputeSelections(plan, shape);
		const bool duplicate = std::ranges::any_of(variants, [&](const ComputeRecipeVariant& existing) {
			return existing.specialization == shape;
		});
		if (!duplicate) {
			variants.push_back({.input = input, .specialization = std::move(shape)});
		}
	};
	const auto roots_fit = [&](const auto& slots, const auto& resources, uint32_t none, auto fixed) {
		for (size_t i = 0; i < resources.size(); ++i) {
			if (slots[i].indirect_root == none || fixed(static_cast<uint32_t>(i))) continue;
			const auto source = resources[i].source;
			if (slots[i].indirect_root != i || source >= plan.descriptor_sources.size() ||
			    !plan.descriptor_sources[source].indirect_descriptor) {
				return false;
			}
		}
		return true;
	};
	for (const auto& sample: recorded) {
		const auto* sample_input = std::get_if<ShaderComputeInputInfo>(&sample.input);
		if (sample.stage != ShaderType::Compute || sample_input == nullptr ||
		    !ShaderRecompiler::IR::ResourceSpecializationFits(program, sample.specialization)) {
			continue;
		}
		auto shape = sample.specialization;
		ShaderRecompiler::IR::NormalizeComputeRecipe(plan, shape);
		const auto data        = ShaderRecompiler::IR::ComputeDataImages(plan, shape);
		const auto fixed_image = [&](uint32_t root) { return root < data.size() && data[root] != 0u; };
		const auto none = [](uint32_t) { return false; };
		if (!roots_fit(shape.images, plan.info.images, ShaderRecompiler::IR::ImageResource::NoIndirectImage, fixed_image) ||
		    !roots_fit(shape.samplers, plan.info.samplers, ShaderRecompiler::IR::SamplerResource::NoIndirectSampler, none) ||
		    !roots_fit(shape.buffers, plan.info.buffers, ShaderRecompiler::IR::BufferResource::NoIndirectBuffer, none)) {
			continue;
		}
		auto input          = base_input;
		input.async_compute = false;
		add_variant(input, shape);
	}
	if (!variants.empty()) {
		return variants;
	}
	using Numeric   = Prospero::TextureNumericClass;
	using Dimension = ShaderRecompiler::Decoder::ImageDimension;
	ShaderRecompiler::IR::ResourceSpecialization base;
	base.buffers.resize(plan.info.buffers.size());
	for (size_t i = 0; i < base.buffers.size(); ++i) {
		if (plan.info.buffers[i].formatted) base.buffers[i].descriptor_format = Prospero::BufferFormat::k32Float;
	}
	base.samplers.resize(plan.info.samplers.size());
	base.images.resize(plan.info.images.size());
	for (size_t i = 0; i < base.images.size(); ++i) {
		const auto& resource = plan.info.images[i];
		auto&       view     = base.images[i];
		view.dimension       = resource.dimension == Dimension::Unknown ? Dimension::Dim2D : resource.dimension;
		view.numeric_class   = resource.atomic ? Numeric::Uint : Numeric::Float;
		view.cube            = resource.cube;
	}
	auto input          = base_input;
	input.async_compute = false;
	add_variant(input, base);
	add_variant(input, std::move(base), true);
	return variants;
}

bool ManifestHasGenericForm(const ManifestModule& module) {
	const auto stage = module.stage;
	return !module.generic_graphics &&
	       (stage == ShaderType::Vertex || stage == ShaderType::Pixel || stage == ShaderType::Mesh);
}

bool ManifestServedByGenericForm(const ManifestModule& module) {
	return ManifestHasGenericForm(module) && !module.runtime_samplers && !module.runtime_buffers;
}

ManifestModule ManifestGenericForm(const ManifestModule& module) {
	return {.stage            = module.stage,
	        .code_hash        = module.code_hash,
	        .back_hash        = module.back_hash,
	        .user_data_count  = module.user_data_count,
	        .push_data_cursor = ShaderRecompiler::IR::PushData::GraphicsStageCursor(module.stage),
	        .generic_graphics = true,
	        .input            = module.input};
}

void MergeLoadedManifest(PipelineManifest& all, std::unordered_map<uint64_t, uint32_t>& module_index,
                         std::unordered_map<uint64_t, uint32_t>& pipeline_index, std::unordered_set<uint32_t>& mixed_float_modes,
                         PipelineManifest& loaded, bool generic_forms, const std::function<void(ManifestModule&)>& host_input,
                         std::vector<uint32_t>* exact_map, std::vector<uint32_t>* generic_map) {
	all.modules.reserve(all.modules.size() + loaded.modules.size());
	all.pipelines.reserve(all.pipelines.size() + loaded.pipelines.size());
	module_index.reserve(module_index.size() + loaded.modules.size());
	pipeline_index.reserve(pipeline_index.size() + loaded.pipelines.size());
	std::vector<uint32_t> key_buf;
	const auto            compute_static_key = [&](const ManifestModule& module) -> std::span<const uint32_t> {
		key_buf.clear();
		std::visit([&](const auto& input) { BuildStageStaticKey(input, key_buf); }, module.input);
		return key_buf;
	};
	const auto merge_float_modes = [](ManifestFloatModes& known, const ManifestFloatModes& seen) {
		bool mixed = false;
		for (size_t i = 0; i < known.size(); i++) {
			if (!seen[i].recorded) continue;
			if (!known[i].recorded) {
				known[i] = seen[i];
			} else if (known[i] != seen[i]) {
				mixed = true;
			}
		}
		return mixed;
	};
	const auto add_pipeline = [&](const ManifestPipeline& pipeline, const std::array<uint32_t, 4>& stages, bool from_assets) {
		const auto [found, inserted] = pipeline_index.try_emplace(
		    ManifestPipelineIdentityWithStages(pipeline, stages), static_cast<uint32_t>(all.pipelines.size()));
		if (inserted) {
			all.pipelines.push_back(pipeline);
			all.pipelines.back().stages      = stages;
			all.pipelines.back().from_assets = from_assets;
		} else if (merge_float_modes(all.pipelines[found->second].float_modes, pipeline.float_modes)) {
			mixed_float_modes.insert(found->second);
		}
	};
	std::vector<uint32_t> indices(loaded.modules.size());
	std::vector<uint32_t> generic_indices(loaded.modules.size(), ManifestPipeline::NoStage);
	for (size_t i = 0; i < loaded.modules.size(); i++) {
		auto& module = loaded.modules[i];
		if (host_input) host_input(module);
		const auto sk = compute_static_key(module);
		if (generic_forms && ManifestHasGenericForm(module)) {
			const auto [found, inserted] = module_index.try_emplace(
			    ManifestGenericModuleIdentity(module, sk), static_cast<uint32_t>(all.modules.size()));
			if (inserted) all.modules.push_back(ManifestGenericForm(module));
			generic_indices[i] = found->second;
		}
		const bool generic           = module.generic_graphics;
		const bool from_compute      = module.from_compute_manifest;
		const auto [found, inserted] = module_index.try_emplace(
		    ManifestModuleIdentity(module, sk), static_cast<uint32_t>(all.modules.size()));
		if (inserted) {
			all.modules.push_back(std::move(module));
		} else if (!from_compute) {
			all.modules[found->second].from_compute_manifest = false;
		}
		indices[i] = found->second;
		if (generic) generic_indices[i] = indices[i];
	}
	static_assert(ManifestNoStage == ManifestPipeline::NoStage);
	for (auto& pipeline: loaded.pipelines) {
		std::array<std::array<uint32_t, 4>, 3> projections {};
		size_t                                 proj_count = 0;
		std::array<uint32_t, 4>                own        = pipeline.stages;
		uint32_t                               present    = 0;
		uint32_t                               capable    = 0;
		bool                                   valid      = true;
		for (size_t slot = 0; slot < pipeline.stages.size(); slot++) {
			const uint32_t src = pipeline.stages[slot];
			if (src == ManifestNoStage) continue;
			if (src >= indices.size()) {
				valid = false;
				break;
			}
			own[slot] = indices[src];
			present |= 1u << slot;
			if (src < generic_indices.size() && generic_indices[src] != ManifestNoStage) capable |= 1u << slot;
		}
		if (valid && capable != 0u) {
			const bool pair = std::popcount(present) <= 2;
			if (pair || capable == present) {
				for (uint32_t subset = capable; subset != 0u; subset = (subset - 1u) & capable) {
					if (!pair && subset != present) continue;
					auto candidate = own;
					for (size_t slot = 0; slot < pipeline.stages.size(); slot++) {
						if ((subset & (1u << slot)) != 0u) candidate[slot] = generic_indices[pipeline.stages[slot]];
					}
					if (candidate == own) continue;
					bool seen = false;
					for (size_t p = 0; p < proj_count; p++) {
						if (projections[p] == candidate) {
							seen = true;
							break;
						}
					}
					if (!seen) projections[proj_count++] = candidate;
				}
			}
		}
		pipeline.stages = own;
		for (size_t p = 0; p < proj_count; p++) {
			add_pipeline(pipeline, projections[p], false);
		}
		add_pipeline(pipeline, pipeline.stages, pipeline.from_assets);
	}
	if (exact_map != nullptr) *exact_map = std::move(indices);
	if (generic_map != nullptr) *generic_map = std::move(generic_indices);
}

std::optional<ShaderRecompiler::ShaderSource> PrepareManifestShader(
    const ManifestModule& record, std::span<const uint32_t> code,
    const ShaderRecompiler::CompileOptions& options, std::string& refusal) {
	auto source = ShaderRecompiler::PrepareShaderSource(code, options);
	if (source.unsupported_call_pc != UINT32_MAX) {
		refusal = fmt::format("unsupported_call_pc_{:x}", source.unsupported_call_pc);
	} else if (source.calls.empty() != record.function_code.empty()) {
		refusal = source.calls.empty() ? "function_code_without_calls" : fmt::format("calls_{}", source.calls.size());
	} else if (!source.calls.empty() && !ShaderRecompiler::LinkShaderSource(source, record.function_code)) {
		refusal = "function_code_does_not_fit";
	} else {
		return source;
	}
	return {};
}

static void NormalizeManifestRecipe(const ManifestModule& record, const ShaderRecompiler::IR::ResourcePlan& plan,
                                    ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	if (record.stage != ShaderType::Compute || record.generic_graphics) return;
	ShaderRecompiler::IR::NormalizeComputeRecipe(plan, specialization);
	ShaderRecompiler::IR::PadComputeSelections(plan, specialization);
}

bool AdaptComputeSpecialization(const ShaderRecompiler::IR::ResourcePlan& plan,
                                ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	if (plan.stage != ShaderType::Compute) {
		return false;
	}
	using Numeric   = Prospero::TextureNumericClass;
	using Dimension = ShaderRecompiler::Decoder::ImageDimension;
	using Format    = Prospero::BufferFormat;
	const auto roots_valid = [](const auto& elements, uint32_t none) {
		for (const auto& element: elements) {
			if (element.indirect_root != none && element.indirect_root >= elements.size()) {
				return false;
			}
		}
		return true;
	};
	const auto buf_none = ShaderRecompiler::IR::BufferResource::NoIndirectBuffer;
	const auto img_none = ShaderRecompiler::IR::ImageResource::NoIndirectImage;
	const auto smp_none = ShaderRecompiler::IR::SamplerResource::NoIndirectSampler;
	if (!roots_valid(specialization.buffers, buf_none) ||
	    !roots_valid(specialization.images, img_none) ||
	    !roots_valid(specialization.samplers, smp_none)) {
		return false;
	}
	const auto default_buffer_format = [](const ShaderRecompiler::IR::BufferResource& resource) {
		if (!resource.formatted) {
			return Format::kInvalid;
		}
		if (resource.descriptor_format != Format::kInvalid) {
			return resource.descriptor_format;
		}
		return resource.atomic ? Format::k32UInt : Format::k32Float;
	};
	const auto image_element_compatible = [](const ShaderRecompiler::IR::ImageResource& resource,
	                                         const ShaderRecompiler::IR::ResourceSpecialization::Image& image) {
		if (image.numeric_class == Numeric::Unsupported || image.dimension == Dimension::Unknown) {
			return false;
		}
		if (resource.dimension != Dimension::Unknown && image.dimension != resource.dimension) {
			return false;
		}
		if (!image.heap && resource.cube && !image.cube) {
			return false;
		}
		if (resource.atomic && image.numeric_class != Numeric::Uint && image.numeric_class != Numeric::Sint) {
			return false;
		}
		if (resource.depth_compare && image.numeric_class != Numeric::Float) {
			return false;
		}
		return true;
	};
	const auto derive_image_element = [](const ShaderRecompiler::IR::ImageResource& resource) {
		ShaderRecompiler::IR::ResourceSpecialization::Image view {};
		view.dimension = resource.dimension != Dimension::Unknown ? resource.dimension : Dimension::Dim2D;
		if (resource.numeric_class != Numeric::Unsupported) {
			view.numeric_class = resource.numeric_class;
		} else if (resource.atomic) {
			view.numeric_class = Numeric::Uint;
		} else if (resource.depth_compare) {
			view.numeric_class = Numeric::Float;
		} else if (ShaderRecompiler::IR::ReadsDepthBits(resource)) {
			view.numeric_class = Numeric::Uint;
		} else if (resource.conversion_format != Format::kInvalid) {
			const auto sampled = Prospero::SampledTextureNumericClass(resource.conversion_format);
			view.numeric_class = sampled != Numeric::Unsupported ? sampled : Numeric::Float;
		} else {
			view.numeric_class = Numeric::Float;
		}
		view.cube              = resource.cube;
		view.conversion_format = resource.conversion_format;
		view.srgb_decode       = resource.srgb_decode;
		view.skip_degamma      = resource.skip_degamma;
		return view;
	};
	const auto specialization_types_sound = [&](const ShaderRecompiler::IR::ResourceSpecialization& candidate) {
		for (size_t i = 0; i < plan.info.buffers.size(); ++i) {
			if (plan.info.buffers[i].formatted && candidate.buffers[i].descriptor_format == Format::kInvalid) {
				return false;
			}
		}
		for (size_t i = 0; i < plan.info.images.size(); ++i) {
			if (!image_element_compatible(plan.info.images[i], candidate.images[i])) {
				return false;
			}
		}
		return true;
	};
	const bool images_fit = specialization.images.size() >= plan.info.images.size();
	const bool samplers_fit = specialization.samplers.size() >= plan.info.samplers.size();
	const bool buffers_grew_only =
	    images_fit && samplers_fit && specialization.buffers.size() < plan.info.buffers.size() &&
	    std::ranges::all_of(specialization.buffers, [&](const auto& b) { return b.indirect_root == buf_none; });
	if (buffers_grew_only) {
		auto candidate = specialization;
		const size_t old_size = candidate.buffers.size();
		candidate.buffers.resize(plan.info.buffers.size());
		for (size_t i = 0; i < old_size; ++i) {
			const auto& resource = plan.info.buffers[i];
			if (!resource.formatted) {
				candidate.buffers[i].descriptor_format = Format::kInvalid;
			} else if (candidate.buffers[i].descriptor_format == Format::kInvalid) {
				candidate.buffers[i].descriptor_format = default_buffer_format(resource);
			}
		}
		for (size_t i = old_size; i < candidate.buffers.size(); ++i) {
			candidate.buffers[i].descriptor_format = default_buffer_format(plan.info.buffers[i]);
		}
		if (specialization_types_sound(candidate)) {
			ShaderRecompiler::IR::NormalizeComputeRecipe(plan, candidate);
			ShaderRecompiler::IR::PadComputeSelections(plan, candidate);
			if (ShaderRecompiler::IR::ResourceSpecializationFits(plan.info, candidate)) {
				specialization = std::move(candidate);
				return true;
			}
		}
	}
	ShaderRecompiler::IR::ResourceSpecialization candidate;
	candidate.buffers.resize(plan.info.buffers.size());
	for (size_t i = 0; i < candidate.buffers.size(); ++i) {
		const auto& resource = plan.info.buffers[i];
		if (i < specialization.buffers.size() && specialization.buffers[i].indirect_root == buf_none) {
			candidate.buffers[i] = specialization.buffers[i];
			if (!resource.formatted) {
				candidate.buffers[i].descriptor_format = Format::kInvalid;
			} else if (candidate.buffers[i].descriptor_format == Format::kInvalid) {
				candidate.buffers[i].descriptor_format = default_buffer_format(resource);
			}
		} else {
			candidate.buffers[i].descriptor_format = default_buffer_format(resource);
		}
	}
	candidate.samplers.resize(plan.info.samplers.size());
	candidate.images.resize(plan.info.images.size());
	for (size_t i = 0; i < candidate.images.size(); ++i) {
		const auto& resource = plan.info.images[i];
		if (i < specialization.images.size() && image_element_compatible(resource, specialization.images[i])) {
			auto view = specialization.images[i];
			if (view.heap) {
				view.cube = resource.cube;
			}
			view.indirect_root              = img_none;
			view.indirect_mapping_offset    = 0;
			view.indirect_search_iterations = 0;
			view.table                      = ShaderRecompiler::IR::ImageResource::NoImageTable;
			view.table_capacity             = 0;
			view.table_mapping_offset       = 0;
			view.table_entry_mask           = 0;
			view.heap                       = false;
			candidate.images[i]             = view;
		} else {
			candidate.images[i] = derive_image_element(resource);
		}
	}
	if (!specialization_types_sound(candidate)) {
		return false;
	}
	ShaderRecompiler::IR::NormalizeComputeRecipe(plan, candidate);
	ShaderRecompiler::IR::PadComputeSelections(plan, candidate);
	if (!ShaderRecompiler::IR::ResourceSpecializationFits(plan.info, candidate)) {
		return false;
	}
	specialization = std::move(candidate);
	return true;
}

bool ResolveManifestSpecialization(const ManifestModule& record, const ShaderRecompiler::IR::Program& program,
                                   const ShaderRecompiler::IR::ResourcePlan& plan,
                                   ShaderRecompiler::IR::ResourceSpecialization& specialization,
                                   std::string& refusal, bool* adapted) {
	if (adapted != nullptr) *adapted = false;
	if (record.generic_graphics) {
		const char* shape_refusal = "shape";
		if (ShaderRecompiler::IR::GenericGraphicsShape(plan, specialization, &shape_refusal)) return true;
		refusal = shape_refusal;
	} else {
		if (ShaderRecompiler::IR::ResourceSpecializationFits(program, specialization)) {
			NormalizeManifestRecipe(record, plan, specialization);
			return true;
		}
		if (record.stage == ShaderType::Compute && AdaptComputeSpecialization(plan, specialization)) {
			if (adapted != nullptr) *adapted = true;
			return true;
		}
		refusal = "specialization_does_not_fit";
	}
	return false;
}

bool ManifestGuestTraversalWorthRetrying(std::string_view refusal) {
	if (refusal == "specialization_does_not_fit" || refusal == "function_code_does_not_fit" ||
	    refusal == "function_code_without_calls" || refusal.starts_with("unsupported_call_pc_") ||
	    refusal.starts_with("calls_")) {
		return false;
	}
	return true;
}

size_t PruneStaleComputeModules(PipelineManifest& manifest, const std::unordered_set<uint64_t>& stale_identities,
                                const std::function<void(ManifestModule&)>& set_host_input) {
	if (stale_identities.empty() || manifest.modules.empty()) {
		return 0;
	}
	std::vector<uint8_t> referenced(manifest.modules.size(), 0);
	for (const auto& pipeline: manifest.pipelines) {
		for (const auto stage: pipeline.stages) {
			if (stage != ManifestPipeline::NoStage && stage < referenced.size()) {
				referenced[stage] = 1;
			}
		}
	}
	std::vector<uint8_t>  drop(manifest.modules.size(), 0);
	std::vector<uint32_t> key_buf;
	size_t                pruned = 0;
	for (size_t i = 0; i < manifest.modules.size(); ++i) {
		const auto& mod = manifest.modules[i];
		if (referenced[i] != 0 || mod.stage != ShaderType::Compute || mod.generic_graphics) {
			continue;
		}
		auto host = mod;
		if (set_host_input) set_host_input(host);
		key_buf.clear();
		std::visit([&](const auto& input) { BuildStageStaticKey(input, key_buf); }, host.input);
		if (stale_identities.contains(ManifestModuleIdentity(mod, key_buf))) {
			drop[i] = 1;
			++pruned;
		}
	}
	if (pruned == 0) {
		return 0;
	}
	std::vector<uint32_t>       remap(manifest.modules.size(), ManifestPipeline::NoStage);
	std::vector<ManifestModule> kept;
	kept.reserve(manifest.modules.size() - pruned);
	for (size_t i = 0; i < manifest.modules.size(); ++i) {
		if (drop[i] != 0) continue;
		remap[i] = static_cast<uint32_t>(kept.size());
		kept.push_back(std::move(manifest.modules[i]));
	}
	for (auto& pipeline: manifest.pipelines) {
		for (auto& stage: pipeline.stages) {
			if (stage != ManifestPipeline::NoStage && stage < remap.size()) {
				stage = remap[stage];
			}
		}
	}
	manifest.modules = std::move(kept);
	return pruned;
}

void FinishManifestSpecialization(const ManifestModule& record, const ShaderRecompiler::IR::ResourcePlan& plan,
                                  bool runtime_stride, ShaderRecompiler::IR::ResourceSpecialization& specialization,
                                  ShaderRecompiler::IR::ResourceSpecialization* addressed) {
	if (runtime_stride) ShaderRecompiler::IR::ReadStridesAtRunTime(plan, specialization);
	if (addressed != nullptr) *addressed = specialization;
#if defined(ANYPS5_KYTY)
	if (record.stage == ShaderType::Compute && !record.generic_graphics)
		ShaderRecompiler::IR::ShareNullBufferVariants(plan, specialization, runtime_stride);
#endif
}

void NormalizeManifestSpecialization(const ManifestModule& record, const ShaderRecompiler::IR::ResourcePlan& plan,
                                     bool runtime_stride, ShaderRecompiler::IR::ResourceSpecialization& specialization,
                                     ShaderRecompiler::IR::ResourceSpecialization* addressed) {
	NormalizeManifestRecipe(record, plan, specialization);
	FinishManifestSpecialization(record, plan, runtime_stride, specialization, addressed);
}

}
