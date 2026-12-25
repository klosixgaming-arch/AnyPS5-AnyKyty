#include "graphics/host_gpu/renderer/drawTemplates.h"

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <type_traits>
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

namespace HW {

struct DrawContextKeyLayout {
	static_assert(std::is_standard_layout_v<Context>);
	static constexpr size_t BlendColor   = offsetof(Context, m_blend_color);
	static constexpr size_t Viewport     = offsetof(Context, m_screen_viewport);
	static constexpr size_t ClipPlanes   = offsetof(Context, m_user_clip_planes);
	static constexpr size_t StencilMask  = offsetof(Context, m_stencil_mask);
	static constexpr size_t DepthClear   = offsetof(Context, m_depth_clear_value);
	static constexpr size_t DepthMin     = offsetof(Context, m_depth_bounds_min);
	static constexpr size_t DepthMax     = offsetof(Context, m_depth_bounds_max);
	static constexpr size_t StencilClear = offsetof(Context, m_stencil_clear_value);
	static constexpr size_t ModeControl  = offsetof(Context, m_mode_control);
	static constexpr size_t PolyOffset   = offsetof(Context, m_poly_offset);

	static_assert(BlendColor + sizeof(HW::BlendColor) <= Viewport);
	static_assert(Viewport + sizeof(HW::ScreenViewport) <= ClipPlanes);
	static_assert(ClipPlanes + sizeof(Context::m_user_clip_planes) <= StencilMask);
	static_assert(StencilMask + sizeof(HW::StencilMask) <= DepthClear);
	static_assert(DepthClear - (StencilMask + sizeof(HW::StencilMask)) < alignof(float));
	static_assert(DepthClear + sizeof(float) == DepthMin);
	static_assert(DepthMin + sizeof(float) == DepthMax);
	static_assert(DepthMax + sizeof(float) == StencilClear);
	static_assert(StencilClear + sizeof(uint8_t) <= ModeControl);
	static_assert(ModeControl - (StencilClear + sizeof(uint8_t)) < alignof(HW::ModeControl));
	static_assert(ModeControl + sizeof(HW::ModeControl) <= PolyOffset);
	static_assert(PolyOffset + sizeof(HW::PolyOffset) <= sizeof(Context));
};

}

uint64_t DrawContextKey(const HW::Context& context) {
	using Layout       = HW::DrawContextKeyLayout;
	const auto* base   = reinterpret_cast<const uint8_t*>(&context);

	XXH3_state_t state;
	XXH3_INITSTATE(&state);
	XXH3_64bits_reset(&state);
	const auto feed_range = [&](size_t begin, size_t end) {
		if (end > begin) {
			XXH3_64bits_update(&state, base + begin, end - begin);
		}
	};
	feed_range(0, Layout::BlendColor);
	feed_range(Layout::BlendColor + sizeof(HW::BlendColor), Layout::Viewport);
	feed_range(Layout::Viewport + sizeof(HW::ScreenViewport), Layout::ClipPlanes);
	feed_range(Layout::ClipPlanes + sizeof(context.GetUserClipPlanes()), Layout::StencilMask);
	const float   depth_clear   = context.GetDepthClearValue();
	const uint8_t stencil_clear = context.GetStencilClearValue();
	XXH3_64bits_update(&state, &depth_clear, sizeof(depth_clear));
	XXH3_64bits_update(&state, &stencil_clear, sizeof(stencil_clear));
	feed_range(Layout::ModeControl, Layout::PolyOffset);
	feed_range(Layout::PolyOffset + sizeof(HW::PolyOffset), sizeof(HW::Context));
	return XXH3_64bits_digest(&state);
}

uint64_t DrawUserConfigKey(const HW::UserConfig& user_config) {
	const auto&                   ge   = user_config.GetGeControl();
	const auto&                   vgpr = user_config.GetGeUserVgprEn();
	const std::array<uint32_t, 4> words {
	    static_cast<uint32_t>(user_config.GetPrimType()),
	    user_config.GetPrimitiveResetControl(),
	    (static_cast<uint32_t>(ge.vertex_group_size) << 16u) | static_cast<uint32_t>(ge.primitive_group_size),
	    (vgpr.vgpr1 ? 1u : 0u) | (vgpr.vgpr2 ? 2u : 0u) | (vgpr.vgpr3 ? 4u : 0u),
	};
	return XXH3_64bits(words.data(), sizeof(words));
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
