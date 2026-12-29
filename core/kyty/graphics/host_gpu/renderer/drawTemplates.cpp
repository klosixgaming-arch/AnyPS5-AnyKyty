#include "graphics/host_gpu/renderer/drawTemplates.h"

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreTypes.h"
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
	const auto values_words = [](const std::vector<ShaderRecompiler::IR::DescriptorValue>& values,
	                             const std::vector<ShaderRecompiler::IR::ImageResource>*   infos) {
		size_t words = 1 + values.size();
		for (size_t i = 0; i < values.size(); ++i) {
			if (infos != nullptr && i < infos->size() && (*infos)[i].heap) {
				continue;
			}
			words += values[i].dword_count;
		}
		return words;
	};
	size_t total_words = 0;
	for (const auto* stage: stages) {
		const auto& snapshot = *stage->resources;
		const auto& infos    = stage->module->info.info.images;
		total_words += 3 + snapshot.image_tables.size() * 2 +
		               values_words(snapshot.images, &infos) + values_words(snapshot.samplers, nullptr);
	}

	constexpr size_t StackWords = 1024;
	std::array<uint32_t, StackWords>           stack_words;
	static thread_local std::vector<uint32_t>  scratch;
	uint32_t*                                  out = stack_words.data();
	if (total_words > StackWords) {
		scratch.resize(total_words);
		out = scratch.data();
	}

	uint32_t*       cursor = out;
	const auto write_u64 = [&](uint64_t value) {
		*cursor++ = static_cast<uint32_t>(value);
		*cursor++ = static_cast<uint32_t>(value >> 32u);
	};
	const auto write_values = [&](const std::vector<ShaderRecompiler::IR::DescriptorValue>& values,
	                              const std::vector<ShaderRecompiler::IR::ImageResource>*   infos) {
		*cursor++ = static_cast<uint32_t>(values.size());
		for (size_t i = 0; i < values.size(); ++i) {
			if (infos != nullptr && i < infos->size() && (*infos)[i].heap) {
				*cursor++ = 0u;
				continue;
			}
			const auto& value = values[i];
			*cursor++         = value.dword_count;
			if (value.dword_count != 0) {
				std::memcpy(cursor, value.dwords.data(), size_t {value.dword_count} * sizeof(uint32_t));
				cursor += value.dword_count;
			}
		}
	};
	for (const auto* stage: stages) {
		write_u64(reinterpret_cast<uint64_t>(stage->module));
		const auto& snapshot = *stage->resources;
		const auto& infos    = stage->module->info.info.images;
		write_values(snapshot.images, &infos);
		write_values(snapshot.samplers, nullptr);
		*cursor++ = static_cast<uint32_t>(snapshot.image_tables.size());
		for (const auto& table: snapshot.image_tables) {
			write_u64(table->slots_id);
		}
	}
	EXIT_IF(cursor != out + total_words);
	const auto key = XXH3_64bits(out, static_cast<size_t>(cursor - out) * sizeof(uint32_t));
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
	constexpr size_t R0Begin = 0;
	constexpr size_t R0Size  = Layout::BlendColor;
	constexpr size_t R1Begin = Layout::BlendColor + sizeof(HW::BlendColor);
	constexpr size_t R1Size  = Layout::Viewport - R1Begin;
	constexpr size_t R2Begin = Layout::Viewport + sizeof(HW::ScreenViewport);
	constexpr size_t R2Size  = Layout::ClipPlanes - R2Begin;
	constexpr size_t R3Begin = Layout::ClipPlanes + sizeof(context.GetUserClipPlanes());
	constexpr size_t R3Size  = Layout::StencilMask - R3Begin;
	constexpr size_t R4Begin = Layout::ModeControl;
	constexpr size_t R4Size  = Layout::PolyOffset - R4Begin;
	constexpr size_t R5Begin = Layout::PolyOffset + sizeof(HW::PolyOffset);
	constexpr size_t R5Size  = sizeof(HW::Context) - R5Begin;
	constexpr size_t TotalBytes =
	    R0Size + R1Size + R2Size + R3Size + sizeof(float) + sizeof(uint8_t) + R4Size + R5Size;

	std::array<uint8_t, TotalBytes> packed;
	uint8_t* dst = packed.data();
	const auto copy_range = [&](size_t begin, size_t size) {
		if constexpr (sizeof(HW::Context) > 0) {
			if (size != 0) {
				std::memcpy(dst, base + begin, size);
				dst += size;
			}
		}
	};
	copy_range(R0Begin, R0Size);
	copy_range(R1Begin, R1Size);
	copy_range(R2Begin, R2Size);
	copy_range(R3Begin, R3Size);
	const float   depth_clear   = context.GetDepthClearValue();
	const uint8_t stencil_clear = context.GetStencilClearValue();
	std::memcpy(dst, &depth_clear, sizeof(depth_clear));
	dst += sizeof(depth_clear);
	std::memcpy(dst, &stencil_clear, sizeof(stencil_clear));
	dst += sizeof(stencil_clear);
	copy_range(R4Begin, R4Size);
	copy_range(R5Begin, R5Size);
	return XXH3_64bits(packed.data(), packed.size());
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
	const bool tess_active = vertex_input.tess.input_control_points != 0;
	const std::array<uint64_t, 8> words64 {
	    resource_key,
	    context_key,
	    user_config_key,
	    vs.es_regs.data_addr,
	    tess_active ? vs.ls_regs.data_addr : 0ull,
	    tess_active ? vs.hs_regs.data_addr : 0ull,
	    vs.gs_regs.data_addr,
	    ps.ps_regs.data_addr};
	append(words64.data(), sizeof(words64));
	const decltype(vs.hs_regs.rsrc1) hs_rsrc1 = tess_active ? vs.hs_regs.rsrc1 : decltype(vs.hs_regs.rsrc1) {};
	const decltype(vs.hs_regs.rsrc2) hs_rsrc2 = tess_active ? vs.hs_regs.rsrc2 : decltype(vs.hs_regs.rsrc2) {};
	append(&hs_rsrc1, sizeof(hs_rsrc1));
	append(&hs_rsrc2, sizeof(hs_rsrc2));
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
