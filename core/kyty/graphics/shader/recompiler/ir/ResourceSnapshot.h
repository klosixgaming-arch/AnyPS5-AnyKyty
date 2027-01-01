#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_RESOURCESNAPSHOT_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_RESOURCESNAPSHOT_H_

#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

struct DescriptorValue {
	std::array<uint32_t, 8> dwords      = {};
	uint32_t                dword_count = 0;

	bool operator==(const DescriptorValue& other) const {
		return dword_count == other.dword_count && dwords == other.dwords;
	}
};

enum class UniformFillKind { None, Buffer, Image, Replicate, Copy, ColorImage2D };

struct UniformFill {
	UniformFillKind          kind         = UniformFillKind::None;
	uint32_t                 resource     = 0;
	std::array<uint32_t, 3> group_stride {};
	uint32_t                 words        = 0;
	uint32_t                 value        = 0;
	uint32_t                 bounded_elements = 0;
	uint32_t                 source           = 0;
	uint32_t                 pattern_elements = 0;
	std::array<uint32_t, 4>  color_values {};
	std::array<uint32_t, 2>  image_offset {};

	bool operator==(const UniformFill&) const = default;
};

struct ProvenImageOverwrite {
	static constexpr uint32_t BoundedXFlag        = 1u << 0u;
	static constexpr uint32_t InclusiveXFlag      = 1u << 1u;
	static constexpr uint32_t BoundedYFlag        = 1u << 2u;
	static constexpr uint32_t InclusiveYFlag      = 1u << 3u;
	static constexpr uint32_t SubTilesXShift      = 4u;
	static constexpr uint32_t SubTilesYShift      = 6u;
	static constexpr uint32_t SubTilesMask        = 3u;
	static constexpr uint32_t SignedXFlag         = 1u << 8u;
	static constexpr uint32_t SignedYFlag         = 1u << 9u;
	static constexpr uint32_t SwizzledLocal1DFlag = 1u << 10u;

	uint32_t                resource     = 0;
	std::array<uint32_t, 2> tile_size {};
	uint32_t                dmask        = 0;
	uint32_t                bound_flags  = 0;
	std::array<uint32_t, 2> image_offset {};
	std::array<uint32_t, 2> image_extent {};

	[[nodiscard]] uint32_t SubTilesX() const noexcept {
		return ((bound_flags >> SubTilesXShift) & SubTilesMask) + 1u;
	}
	[[nodiscard]] uint32_t SubTilesY() const noexcept {
		return ((bound_flags >> SubTilesYShift) & SubTilesMask) + 1u;
	}

	bool operator==(const ProvenImageOverwrite&) const = default;
};

struct ImageTableSnapshot {
	uint64_t                     base         = 0;
	uint64_t                     size         = 0;
	uint32_t                     offset       = 0;
	uint32_t                     entry_mask   = 0;
	bool                         r128         = false;
	std::vector<uint32_t>        raw;
	std::vector<DescriptorValue> slots;
	std::vector<uint32_t>        mapping;
	uint64_t                     slots_id = 0;

	bool Matches(uint64_t address, uint64_t length, uint32_t first, uint32_t mask, bool short_descriptor) const {
		return base == address && size == length && offset == first && entry_mask == mask &&
		       r128 == short_descriptor;
	}
};

using ImageTableSnapshotPtr = std::shared_ptr<const ImageTableSnapshot>;

struct GpuFlatLoad {
	uint64_t address = 0;
	uint32_t slot    = 0;
	uint32_t count   = 0;
};

struct ResourceSnapshot {
	std::vector<DescriptorValue> buffers;
	std::vector<DescriptorValue> images;
	std::vector<DescriptorValue> samplers;
	std::vector<uint32_t>        graphics_image_banks;
	std::vector<uint32_t>        flattened_srt;
	std::vector<ImageTableSnapshotPtr> image_tables;
	std::vector<uint32_t>        user_data;
	std::vector<std::pair<uint64_t, uint64_t>> specialization_reads;
	UniformFill                 uniform_fill;
	std::vector<ProvenImageOverwrite> image_overwrites;
	mutable std::vector<GpuFlatLoad> gpu_flat_loads;
	mutable bool                     flattened_srt_known = true;
};

}

#endif
