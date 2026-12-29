#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DYNAMICSTATE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DYNAMICSTATE_H_

#include "common/assert.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <span>

namespace Libs::Graphics {

struct GraphicContext;

struct StencilOps {
	vk::StencilOp fail_op {};
	vk::StencilOp pass_op {};
	vk::StencilOp depth_fail_op {};
	vk::CompareOp compare_op {};

	bool operator==(const StencilOps& other) const {
		return fail_op == other.fail_op && pass_op == other.pass_op &&
		       depth_fail_op == other.depth_fail_op && compare_op == other.compare_op;
	}
};

struct DynamicState {
	static constexpr uint32_t DirtyViewports               = 1u << 0;
	static constexpr uint32_t DirtyScissors                = 1u << 1;
	static constexpr uint32_t DirtyDepthTestEnabled        = 1u << 2;
	static constexpr uint32_t DirtyDepthWriteEnabled       = 1u << 3;
	static constexpr uint32_t DirtyDepthCompareOp          = 1u << 4;
	static constexpr uint32_t DirtyDepthBoundsTestEnabled  = 1u << 5;
	static constexpr uint32_t DirtyDepthBounds             = 1u << 6;
	static constexpr uint32_t DirtyDepthBiasEnabled        = 1u << 7;
	static constexpr uint32_t DirtyDepthBias               = 1u << 8;
	static constexpr uint32_t DirtyStencilTestEnabled      = 1u << 9;
	static constexpr uint32_t DirtyStencilFrontOps         = 1u << 10;
	static constexpr uint32_t DirtyStencilFrontReference   = 1u << 11;
	static constexpr uint32_t DirtyStencilFrontWriteMask   = 1u << 12;
	static constexpr uint32_t DirtyStencilFrontCompareMask = 1u << 13;
	static constexpr uint32_t DirtyStencilBackOps          = 1u << 14;
	static constexpr uint32_t DirtyStencilBackReference    = 1u << 15;
	static constexpr uint32_t DirtyStencilBackWriteMask    = 1u << 16;
	static constexpr uint32_t DirtyStencilBackCompareMask  = 1u << 17;
	static constexpr uint32_t DirtyStencilState =
	    DirtyStencilFrontOps | DirtyStencilFrontReference | DirtyStencilFrontWriteMask |
	    DirtyStencilFrontCompareMask | DirtyStencilBackOps | DirtyStencilBackReference |
	    DirtyStencilBackWriteMask | DirtyStencilBackCompareMask;
	static constexpr uint32_t DirtyCullMode                = 1u << 18;
	static constexpr uint32_t DirtyFrontFace               = 1u << 19;
	static constexpr uint32_t DirtyBlendConstants          = 1u << 20;
	static constexpr uint32_t DirtyLineWidth               = 1u << 21;
	static constexpr uint32_t DirtyFeedbackLoopAspects     = 1u << 22;
	static constexpr uint32_t DirtyDepthClipEnabled        = 1u << 23;
	static constexpr uint32_t DirtyAll                     = (1u << 24) - 1u;
	static constexpr uint32_t DirtyDepthGroup =
	    DirtyDepthTestEnabled | DirtyDepthWriteEnabled | DirtyDepthCompareOp |
	    DirtyDepthBoundsTestEnabled | DirtyDepthBounds | DirtyDepthBiasEnabled | DirtyDepthBias;
	static constexpr uint32_t DirtyStencilGroup =
	    DirtyStencilTestEnabled | DirtyStencilFrontOps | DirtyStencilFrontReference |
	    DirtyStencilFrontWriteMask | DirtyStencilFrontCompareMask | DirtyStencilBackOps |
	    DirtyStencilBackReference | DirtyStencilBackWriteMask | DirtyStencilBackCompareMask;
	static constexpr uint32_t DirtyRasterMiscGroup =
	    DirtyCullMode | DirtyFrontFace | DirtyBlendConstants | DirtyLineWidth |
	    DirtyFeedbackLoopAspects | DirtyDepthClipEnabled;

	uint32_t dirty_mask = 0;

	std::array<vk::Viewport, 16> viewports {};
	std::array<vk::Rect2D, 16>   scissors {};
	uint32_t                   num_viewports {};
	uint32_t                   num_scissors {};

	bool          depth_test_enabled {};
	bool          depth_write_enabled {};
	vk::CompareOp depth_compare_op {};

	bool  depth_bounds_test_enabled {};
	float depth_bounds_min {};
	float depth_bounds_max {};

	bool  depth_bias_enabled {};
	float depth_bias_constant {};
	float depth_bias_clamp {};
	float depth_bias_slope {};
	bool  depth_bias_unorm {};

	bool       stencil_test_enabled {};
	StencilOps stencil_front_ops {};
	uint32_t   stencil_front_reference {};
	uint32_t   stencil_front_write_mask {};
	uint32_t   stencil_front_compare_mask {};
	StencilOps stencil_back_ops {};
	uint32_t   stencil_back_reference {};
	uint32_t   stencil_back_write_mask {};
	uint32_t   stencil_back_compare_mask {};

	vk::CullModeFlags cull_mode {};
	vk::FrontFace     front_face {};

	std::array<float, 4> blend_constants {};
	float                line_width {};
	vk::ImageAspectFlags feedback_loop_aspects {};
	bool                 depth_clip_enabled {};
	uint64_t             generation {};

	void Commit(const GraphicContext& graphics, CommandRecorder cmdbuf) {
		if (dirty_mask == 0) {
			return;
		}
		const uint32_t active =
		    dirty_mask & ~((depth_test_enabled ? 0u : DirtyDepthCompareOp) |
		                   (depth_bounds_test_enabled ? 0u : DirtyDepthBounds) |
		                   (depth_bias_enabled ? 0u : DirtyDepthBias) |
		                   (stencil_test_enabled ? 0u : DirtyStencilState));
		if (active == 0) {
			return;
		}
		CommitSlow(graphics, cmdbuf);
	}

	void CommitSlow(const GraphicContext& graphics, CommandRecorder cmdbuf);

	void Assign(const DynamicState& values) {
		SetViewports(std::span(values.viewports).first(values.num_viewports));
		SetScissors(std::span(values.scissors).first(values.num_scissors));
		SetDepthTestEnabled(values.depth_test_enabled);
		SetDepthWriteEnabled(values.depth_write_enabled);
		SetDepthCompareOp(values.depth_compare_op);
		SetDepthBoundsTestEnabled(values.depth_bounds_test_enabled);
		SetDepthBounds(values.depth_bounds_min, values.depth_bounds_max);
		SetDepthBiasEnabled(values.depth_bias_enabled);
		SetDepthBias(values.depth_bias_constant, values.depth_bias_clamp, values.depth_bias_slope,
		             values.depth_bias_unorm);
		SetStencilTestEnabled(values.stencil_test_enabled);
		SetStencilOps(values.stencil_front_ops, values.stencil_back_ops);
		SetStencilReferences(values.stencil_front_reference, values.stencil_back_reference);
		SetStencilWriteMasks(values.stencil_front_write_mask, values.stencil_back_write_mask);
		SetStencilCompareMasks(values.stencil_front_compare_mask, values.stencil_back_compare_mask);
		SetBlendConstants(values.blend_constants);
		SetCullMode(values.cull_mode);
		SetFrontFace(values.front_face);
		SetLineWidth(values.line_width);
		SetAttachmentFeedbackLoopAspects(values.feedback_loop_aspects);
		SetDepthClipEnabled(values.depth_clip_enabled);
	}

	bool BiasTowardViewer(float units, float slope) {
		if (!depth_test_enabled || depth_write_enabled || depth_bias_enabled) {
			return false;
		}
		float sign = 0.0f;
		switch (depth_compare_op) {
			case vk::CompareOp::eLess:
			case vk::CompareOp::eLessOrEqual: sign = -1.0f; break;
			case vk::CompareOp::eGreater:
			case vk::CompareOp::eGreaterOrEqual: sign = 1.0f; break;
			default: return false;
		}
		SetDepthBiasEnabled(true);
		SetDepthBias(sign * units, 0.0f, sign * slope);
		return true;
	}

	void Invalidate() {
		dirty_mask = DirtyAll;
		++generation;
	}

	[[nodiscard]] uint64_t Generation() const noexcept { return generation; }
	void                   MoveGeneration() noexcept { ++generation; }

	void SetViewports(std::span<const vk::Viewport> viewports_) {
		EXIT_IF(viewports_.size() > viewports.size());
		if (viewports_.size() == 1u && num_viewports == 1u) {
			if (viewports[0] != viewports_[0]) {
				viewports[0] = viewports_[0];
				dirty_mask |= DirtyViewports;
			}
			return;
		}
		if (!std::ranges::equal(std::span(viewports).first(num_viewports), viewports_)) {
			std::ranges::copy(viewports_, viewports.begin());
			num_viewports = static_cast<uint32_t>(viewports_.size());
			dirty_mask |= DirtyViewports;
		}
	}

	void SetScissors(std::span<const vk::Rect2D> scissors_) {
		EXIT_IF(scissors_.size() > scissors.size());
		if (scissors_.size() == 1u && num_scissors == 1u) {
			if (scissors[0] != scissors_[0]) {
				scissors[0] = scissors_[0];
				dirty_mask |= DirtyScissors;
			}
			return;
		}
		if (!std::ranges::equal(std::span(scissors).first(num_scissors), scissors_)) {
			std::ranges::copy(scissors_, scissors.begin());
			num_scissors = static_cast<uint32_t>(scissors_.size());
			dirty_mask |= DirtyScissors;
		}
	}

	void SetDepthTestEnabled(const bool enabled) {
		if (depth_test_enabled != enabled) {
			depth_test_enabled = enabled;
			dirty_mask |= DirtyDepthTestEnabled;
		}
	}

	void SetDepthWriteEnabled(const bool enabled) {
		if (depth_write_enabled != enabled) {
			depth_write_enabled = enabled;
			dirty_mask |= DirtyDepthWriteEnabled;
		}
	}

	void SetDepthCompareOp(const vk::CompareOp compare_op) {
		if (depth_compare_op != compare_op) {
			depth_compare_op = compare_op;
			dirty_mask |= DirtyDepthCompareOp;
		}
	}

	void SetDepthBoundsTestEnabled(const bool enabled) {
		if (depth_bounds_test_enabled != enabled) {
			depth_bounds_test_enabled = enabled;
			dirty_mask |= DirtyDepthBoundsTestEnabled;
		}
	}

	void SetDepthBounds(const float min, const float max) {
		if (depth_bounds_min != min || depth_bounds_max != max) {
			depth_bounds_min = min;
			depth_bounds_max = max;
			dirty_mask |= DirtyDepthBounds;
		}
	}

	void SetDepthBiasEnabled(const bool enabled) {
		if (depth_bias_enabled != enabled) {
			depth_bias_enabled = enabled;
			dirty_mask |= DirtyDepthBiasEnabled;
		}
	}

	void SetDepthBias(const float constant, const float clamp, const float slope,
	                  const bool unorm = false) {
		if (depth_bias_constant != constant || depth_bias_clamp != clamp ||
		    depth_bias_slope != slope || depth_bias_unorm != unorm) {
			depth_bias_constant = constant;
			depth_bias_clamp    = clamp;
			depth_bias_slope    = slope;
			depth_bias_unorm    = unorm;
			dirty_mask |= DirtyDepthBias;
		}
	}

	void SetStencilTestEnabled(const bool enabled) {
		if (stencil_test_enabled != enabled) {
			stencil_test_enabled = enabled;
			dirty_mask |= DirtyStencilTestEnabled;
		}
	}

	void SetStencilOps(const StencilOps& front_ops, const StencilOps& back_ops) {
		if (stencil_front_ops != front_ops) {
			stencil_front_ops = front_ops;
			dirty_mask |= DirtyStencilFrontOps;
		}
		if (stencil_back_ops != back_ops) {
			stencil_back_ops = back_ops;
			dirty_mask |= DirtyStencilBackOps;
		}
	}

	void SetStencilReferences(const uint32_t front_reference, const uint32_t back_reference) {
		if (stencil_front_reference != front_reference) {
			stencil_front_reference = front_reference;
			dirty_mask |= DirtyStencilFrontReference;
		}
		if (stencil_back_reference != back_reference) {
			stencil_back_reference = back_reference;
			dirty_mask |= DirtyStencilBackReference;
		}
	}

	void SetStencilWriteMasks(const uint32_t front_write_mask, const uint32_t back_write_mask) {
		if (stencil_front_write_mask != front_write_mask) {
			stencil_front_write_mask = front_write_mask;
			dirty_mask |= DirtyStencilFrontWriteMask;
		}
		if (stencil_back_write_mask != back_write_mask) {
			stencil_back_write_mask = back_write_mask;
			dirty_mask |= DirtyStencilBackWriteMask;
		}
	}

	void SetStencilCompareMasks(const uint32_t front_compare_mask,
	                            const uint32_t back_compare_mask) {
		if (stencil_front_compare_mask != front_compare_mask) {
			stencil_front_compare_mask = front_compare_mask;
			dirty_mask |= DirtyStencilFrontCompareMask;
		}
		if (stencil_back_compare_mask != back_compare_mask) {
			stencil_back_compare_mask = back_compare_mask;
			dirty_mask |= DirtyStencilBackCompareMask;
		}
	}

	void SetCullMode(const vk::CullModeFlags cull_mode_) {
		if (cull_mode != cull_mode_) {
			cull_mode = cull_mode_;
			dirty_mask |= DirtyCullMode;
		}
	}

	void SetFrontFace(const vk::FrontFace front_face_) {
		if (front_face != front_face_) {
			front_face = front_face_;
			dirty_mask |= DirtyFrontFace;
		}
	}

	void SetBlendConstants(const std::array<float, 4>& blend_constants_) {
		if (blend_constants != blend_constants_) {
			blend_constants = blend_constants_;
			dirty_mask |= DirtyBlendConstants;
		}
	}

	void SetLineWidth(const float width) {
		if (line_width != width) {
			line_width = width;
			dirty_mask |= DirtyLineWidth;
		}
	}

	void SetAttachmentFeedbackLoopAspects(const vk::ImageAspectFlags aspects) {
		if (feedback_loop_aspects != aspects) {
			feedback_loop_aspects = aspects;
			dirty_mask |= DirtyFeedbackLoopAspects;
		}
	}

	void SetDepthClipEnabled(const bool enabled) {
		if (depth_clip_enabled != enabled) {
			depth_clip_enabled = enabled;
			dirty_mask |= DirtyDepthClipEnabled;
		}
	}
};

}

#endif
