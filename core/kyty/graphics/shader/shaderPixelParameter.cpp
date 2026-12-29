#include "graphics/shader/shader.h"

#include "common/assert.h"

#include <bit>

namespace Libs::Graphics {

namespace {

constexpr uint32_t PsInputOffsetMask = 0x0000001fu;
constexpr uint32_t PsInputFlatShade  = 0x00000400u;

[[nodiscard]] constexpr uint32_t ShaderPixelExportPresentMask(uint32_t shader_mask) noexcept {
	const uint32_t nz = (((shader_mask & 0x77777777u) + 0x77777777u) | shader_mask) & 0x88888888u;
	uint32_t       m  = nz >> 3u;
	m                 = (m | (m >> 3u)) & 0x03030303u;
	return (m * 0x01041040u) >> 24u;
}

constexpr auto MakeExportTargetLut() {
	std::array<std::array<uint8_t, 8>, 256> table {};
	for (uint32_t present = 0; present < 256u; present++) {
		table[present].fill(0xffu);
		uint32_t remaining = present;
		uint32_t idx       = 0;
		while (remaining != 0u) {
			const auto bit           = static_cast<uint8_t>(std::countr_zero(remaining));
			table[present][idx++]    = bit;
			remaining &= remaining - 1u;
		}
	}
	return table;
}

constexpr auto kExportTargetLut = MakeExportTargetLut();

}

uint32_t ShaderPixelExportTarget(uint32_t shader_mask, uint32_t export_index) {
	if (export_index >= 8u) {
		return UINT32_MAX;
	}
	const uint32_t slot =
	    kExportTargetLut[ShaderPixelExportPresentMask(shader_mask)][export_index];
	return slot < 8u ? slot : UINT32_MAX;
}

#if defined(ANYPS5_KYTY)
uint32_t ShaderPixelPackedBlendSlots(const ShaderPixelInputInfo& info) {
	uint32_t       slots      = 0;
	uint32_t       blend_mask = info.target_packed_blend_mask & 0xffu;
	if (blend_mask == 0u) {
		return 0u;
	}
	const auto& row = kExportTargetLut[ShaderPixelExportPresentMask(info.target_shader_mask)];
	while (blend_mask != 0u) {
		const auto export_index = static_cast<uint32_t>(std::countr_zero(blend_mask));
		const auto slot         = static_cast<uint32_t>(row[export_index]);
		EXIT_IF(slot >= 8u);
		slots |= 1u << slot;
		blend_mask &= blend_mask - 1u;
	}
	return slots;
}
#endif

uint32_t ShaderPixelParameterMappedLocation(const ShaderPixelInputInfo& info, uint32_t input) {
	return input < info.input_num ? info.interpolator_settings[input] & PsInputOffsetMask : input;
}

uint32_t ShaderPixelParameterLocation(const ShaderPixelInputInfo& info,
                                      std::span<const uint32_t> active_inputs, uint32_t input) {
	if (info.parameter_mode != ShaderPixelParameterMode::Rectangle) {
		return ShaderPixelParameterMappedLocation(info, input);
	}
	uint32_t used_mask = 0;
	for (const auto active_input: active_inputs) {
		used_mask |= uint32_t {1} << ShaderPixelParameterMappedLocation(info, active_input);
	}
	std::array<uint32_t, 64> group_locations;
	group_locations.fill(UINT32_MAX);
	for (const auto active_input: active_inputs) {
		const auto mapped   = ShaderPixelParameterMappedLocation(info, active_input);
		const auto group    = mapped * 2u + ShaderPixelParameterIsFlat(info, active_input);
		auto&      location = group_locations[group];
		if (location == UINT32_MAX) {
			location = mapped;
			if (group_locations[group ^ 1u] != UINT32_MAX) {
				location = static_cast<uint32_t>(std::countr_one(used_mask));
				EXIT_NOT_IMPLEMENTED(location >= 32u);
			}
			used_mask |= uint32_t {1} << location;
		}

		if (active_input == input) {
			return location;
		}
	}
	return ShaderPixelParameterMappedLocation(info, input);
}

bool ShaderPixelParameterIsFlat(const ShaderPixelInputInfo& info, uint32_t input) {
	return input < info.input_num && (info.interpolator_settings[input] & PsInputFlatShade) != 0 &&
	       !ShaderPixelParameterIsCustom(info, input);
}

bool ShaderPixelParameterIsCustom(const ShaderPixelInputInfo& info, uint32_t input) {
	return input < 32u && (info.custom_interpolation_mask & (1u << input)) != 0;
}

bool ShaderPixelParameterAliasing(const ShaderPixelInputInfo& info) {
	uint32_t flat_mask   = 0;
	uint32_t smooth_mask = 0;
	for (uint32_t input = 0; input < info.input_num; input++) {
		const uint32_t bit = uint32_t {1} << (info.interpolator_settings[input] & PsInputOffsetMask);
		if (ShaderPixelParameterIsFlat(info, input)) {
			flat_mask |= bit;
		} else {
			smooth_mask |= bit;
		}
	}
	return (flat_mask & smooth_mask) != 0u;
}

ShaderPixelParameterMode ShaderPixelParameterKeyMode(const ShaderPixelInputInfo& info) {
	return info.parameter_mode == ShaderPixelParameterMode::Rectangle && ShaderPixelParameterAliasing(info)
	           ? ShaderPixelParameterMode::Rectangle
	           : ShaderPixelParameterMode::FirstVertex;
}

bool ShaderPixelExportMappingIsData(const ShaderPixelInputInfo& info, uint32_t export_index) {
	return export_index < info.target_export_mapping.size() &&
	       (info.target_packed_unorm_mask & (1u << export_index)) == 0u &&
	       info.alpha_blend_source == ShaderAlphaBlendSource::None;
}

std::array<uint32_t, ShaderDrawWords::Max> ShaderDrawWords::Of(const ShaderPixelInputInfo*  pixel,
                                                               const ShaderVertexInputInfo* vertex) {
	std::array<uint32_t, Max> words {};
	if (pixel != nullptr) {
		if (pixel->parameter_mode == ShaderPixelParameterMode::LastVertex) words[Flags] |= LastVertex;
		for (uint32_t index = 0; index < pixel->target_export_mapping.size(); index++) {
			const auto mapping = ShaderPixelExportMappingIsData(*pixel, index)
			                         ? pixel->target_export_mapping[index]
			                         : Prospero::ColorComponentMapping {};
			words[MappingWord(index)] |= uint32_t {mapping.packed} << MappingShift(index);
		}
	}
	if (vertex != nullptr &&
	    (vertex->logical_stage == ShaderType::Vertex || vertex->logical_stage == ShaderType::Local) &&
	    vertex->indirect_draw) {
		words[Flags] |= Indirect;
	}
	return words;
}

}
