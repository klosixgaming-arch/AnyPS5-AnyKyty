#include "graphics/host_gpu/renderer/drawTemplates.h"

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>
#define XXH_STATIC_LINKING_ONLY
#include <xxhash.h>

namespace Libs::Graphics {

uint64_t DrawResourceKey(std::span<const ShaderStageRuntime* const> stages) {
	if (stages.empty()) {
		return 0;
	}
	constexpr size_t StackWords = 512;
	std::array<uint32_t, StackWords> stack_words;
	size_t                           count = 0;
	std::vector<uint32_t>            overflow;
	const auto append_word = [&](uint32_t word) {
		if (overflow.empty()) {
			if (count < StackWords) {
				stack_words[count++] = word;
				return;
			}
			overflow.assign(stack_words.begin(), stack_words.end());
		}
		overflow.push_back(word);
	};
	const auto append_words = [&](const uint32_t* source, size_t n) {
		if (n == 0) {
			return;
		}
		if (overflow.empty()) {
			if (count + n <= StackWords) {
				std::memcpy(stack_words.data() + count, source, n * sizeof(uint32_t));
				count += n;
				return;
			}
			overflow.reserve(count + n);
			overflow.assign(stack_words.begin(), stack_words.begin() + count);
		}
		overflow.insert(overflow.end(), source, source + n);
	};
	const auto add_pointer = [&](const void* pointer) {
		const auto value = reinterpret_cast<uint64_t>(pointer);
		append_word(static_cast<uint32_t>(value));
		append_word(static_cast<uint32_t>(value >> 32u));
	};
	const auto add_values = [&](const std::vector<ShaderRecompiler::IR::DescriptorValue>& values) {
		append_word(static_cast<uint32_t>(values.size()));
		for (const auto& value: values) {
			append_word(value.dword_count);
			append_words(value.dwords.data(), value.dword_count);
		}
	};
	for (const auto* stage: stages) {
		add_pointer(stage->module);
		const auto& snapshot = *stage->resources;
		add_values(snapshot.images);
		add_values(snapshot.samplers);
		append_word(static_cast<uint32_t>(snapshot.image_tables.size()));
		for (const auto& table: snapshot.image_tables) {
			append_word(static_cast<uint32_t>(table->slots_id));
			append_word(static_cast<uint32_t>(table->slots_id >> 32u));
		}
	}
	const uint32_t* data = overflow.empty() ? stack_words.data() : overflow.data();
	const size_t    size = overflow.empty() ? count : overflow.size();
	const auto      key  = XXH3_64bits(data, size * sizeof(uint32_t));
	return key != 0 ? key : 1;
}

uint64_t DrawContextKey(const HW::Context& context) {
	const auto* base   = reinterpret_cast<const uint8_t*>(&context);
	const auto  offset = [&](const void* field) -> size_t {
		return static_cast<size_t>(static_cast<const uint8_t*>(field) - base);
	};
	const size_t off_blend_color  = offset(&context.GetBlendColor());
	const size_t off_viewport     = offset(&context.GetScreenViewport());
	const size_t off_clip_planes  = offset(&context.GetUserClipPlanes());
	const size_t off_stencil_mask = offset(&context.GetStencilMask());
	const size_t off_mode_control = offset(&context.GetModeControl());
	const size_t off_poly_offset  = offset(&context.GetPolyOffset());

	XXH3_state_t state;
	XXH3_INITSTATE(&state);
	XXH3_64bits_reset(&state);
	const auto feed_range = [&](size_t begin, size_t end) {
		if (end > begin) {
			XXH3_64bits_update(&state, base + begin, end - begin);
		}
	};
	feed_range(0, off_blend_color);
	feed_range(off_blend_color + sizeof(HW::BlendColor), off_viewport);
	feed_range(off_viewport + sizeof(HW::ScreenViewport), off_clip_planes);
	feed_range(off_clip_planes + sizeof(context.GetUserClipPlanes()), off_stencil_mask);
	const float   depth_clear   = context.GetDepthClearValue();
	const uint8_t stencil_clear = context.GetStencilClearValue();
	XXH3_64bits_update(&state, &depth_clear, sizeof(depth_clear));
	XXH3_64bits_update(&state, &stencil_clear, sizeof(stencil_clear));
	feed_range(off_mode_control, off_poly_offset);
	feed_range(off_poly_offset + sizeof(HW::PolyOffset), sizeof(HW::Context));
	return XXH3_64bits_digest(&state);
}

uint64_t DrawUserConfigKey(const HW::UserConfig& user_config) {
	HW::UserConfig copy = user_config;
	copy.SetIndexOffset(0);
	copy.SetObjectId(0);
	return XXH3_64bits(&copy, sizeof(copy));
}

uint64_t DrawStateKey(uint64_t resource_key, uint64_t context_key, uint64_t user_config_key,
                      const HW::Shader& shaders, const ShaderVertexInputInfo& vertex_input) {
	const auto& vs         = shaders.GetVs();
	const auto& ps         = shaders.GetPs();
	const auto  buffers    = std::clamp(vertex_input.buffers_num, 0, ShaderVertexInputInfo::RES_MAX);
	const auto  attributes = std::clamp(vertex_input.resources_num, 0, ShaderVertexInputInfo::RES_MAX);
	constexpr size_t MaxBytes =
	    sizeof(uint64_t) * 8 + sizeof(vs.hs_regs.rsrc1) + sizeof(vs.hs_regs.rsrc2) +
	    sizeof(vs.gs_regs.rsrc1) + sizeof(vs.gs_regs.rsrc2) + sizeof(ps.ps_regs.rsrc1) +
	    sizeof(ps.ps_regs.rsrc2) + sizeof(uint32_t) * (2 + 2 * ShaderVertexInputInfo::RES_MAX * 2);
	alignas(uint64_t) std::byte buffer[MaxBytes];
	auto* cursor = buffer;
	const auto append = [&](const void* source, size_t bytes) {
		std::memcpy(cursor, source, bytes);
		cursor += bytes;
	};
	const std::array<uint64_t, 8> words64 {
	    resource_key,          context_key,           user_config_key,       vs.es_regs.data_addr,
	    vs.ls_regs.data_addr,  vs.hs_regs.data_addr,  vs.gs_regs.data_addr,  ps.ps_regs.data_addr};
	append(words64.data(), sizeof(words64));
	append(&vs.hs_regs.rsrc1, sizeof(vs.hs_regs.rsrc1));
	append(&vs.hs_regs.rsrc2, sizeof(vs.hs_regs.rsrc2));
	append(&vs.gs_regs.rsrc1, sizeof(vs.gs_regs.rsrc1));
	append(&vs.gs_regs.rsrc2, sizeof(vs.gs_regs.rsrc2));
	append(&ps.ps_regs.rsrc1, sizeof(ps.ps_regs.rsrc1));
	append(&ps.ps_regs.rsrc2, sizeof(ps.ps_regs.rsrc2));
	const auto u32_buffers    = static_cast<uint32_t>(buffers);
	const auto u32_attributes = static_cast<uint32_t>(attributes);
	append(&u32_buffers, sizeof(u32_buffers));
	append(&u32_attributes, sizeof(u32_attributes));
	for (int binding = 0; binding < buffers; binding++) {
		const std::array<uint32_t, 2> pair {vertex_input.buffers[binding].stride,
		                                    vertex_input.buffers[binding].fetch_index};
		append(pair.data(), sizeof(pair));
	}
	for (int attribute = 0; attribute < attributes; attribute++) {
		const auto binding = vertex_input.resources_dst[attribute].buffer_index;
		const auto base    = binding >= 0 && binding < buffers ? vertex_input.buffers[binding].addr : 0;
		const std::array<uint32_t, 2> pair {
		    static_cast<uint32_t>(vertex_input.resources[attribute].Base48() - base),
		    static_cast<uint32_t>(binding)};
		append(pair.data(), sizeof(pair));
	}
	const auto hash = XXH3_64bits(buffer, static_cast<size_t>(cursor - buffer));
	return hash != 0 ? hash : 1;
}

static int DrawTemplatesMode() {
	static const int mode = [] {
		const char* value = std::getenv("KYTY_DRAW_TEMPLATES");
#if defined(ANYPS5_KYTY)
		if (value == nullptr || value[0] == 0) return 2;
#endif
		return value == nullptr || value[0] == 0 || value[0] == '0' ? 0 : value[0] == '2' ? 2 : 1;
	}();
	return mode;
}

bool DrawTemplatesEnabled() {
	return DrawTemplatesMode() != 0;
}

bool DrawStateTemplatesEnabled() {
	return DrawTemplatesMode() == 2;
}

bool DrawBuffersEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_DRAW_BUFFERS");
#if defined(ANYPS5_KYTY)
		if (value == nullptr || value[0] == 0) return true;
#endif
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

}
