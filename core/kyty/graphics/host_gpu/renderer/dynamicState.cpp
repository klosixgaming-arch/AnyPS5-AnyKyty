#include "graphics/host_gpu/renderer/dynamicState.h"

#include "graphics/host_gpu/graphicContext.h"

namespace Libs::Graphics {

void DynamicState::CommitSlow(const GraphicContext& graphics, CommandRecorder cmdbuf) {
	uint32_t mask = dirty_mask;
	if (mask & DirtyViewports) {
		mask &= ~DirtyViewports;
		cmdbuf.setViewportWithCount(num_viewports, viewports.data());
	}
	if (mask & DirtyScissors) {
		mask &= ~DirtyScissors;
		cmdbuf.setScissorWithCount(num_scissors, scissors.data());
	}
	if ((mask & DirtyDepthGroup) != 0u) {
		if (mask & DirtyDepthTestEnabled) {
			mask &= ~DirtyDepthTestEnabled;
			cmdbuf.setDepthTestEnable(depth_test_enabled);
		}
		if (mask & DirtyDepthWriteEnabled) {
			mask &= ~DirtyDepthWriteEnabled;
			cmdbuf.setDepthWriteEnable(depth_write_enabled);
		}
		if (depth_test_enabled && (mask & DirtyDepthCompareOp)) {
			mask &= ~DirtyDepthCompareOp;
			cmdbuf.setDepthCompareOp(depth_compare_op);
		}
		if (mask & DirtyDepthBoundsTestEnabled) {
			mask &= ~DirtyDepthBoundsTestEnabled;
#if !defined(__APPLE__)
			cmdbuf.setDepthBoundsTestEnable(depth_bounds_test_enabled);
#endif
		}
		if (depth_bounds_test_enabled && (mask & DirtyDepthBounds)) {
			mask &= ~DirtyDepthBounds;
#if !defined(__APPLE__)
			cmdbuf.setDepthBounds(depth_bounds_min, depth_bounds_max);
#endif
		}
		if (mask & DirtyDepthBiasEnabled) {
			mask &= ~DirtyDepthBiasEnabled;
			cmdbuf.setDepthBiasEnable(depth_bias_enabled);
		}
		if (depth_bias_enabled && (mask & DirtyDepthBias)) {
			mask &= ~DirtyDepthBias;
			if (depth_bias_unorm && graphics.depth_bias_control_enabled) {
				cmdbuf.setDepthBias2EXT(depth_bias_constant, depth_bias_clamp, depth_bias_slope,
				                        true);
			} else {
				cmdbuf.setDepthBias(depth_bias_constant, depth_bias_clamp, depth_bias_slope);
			}
		}
	}
	if ((mask & DirtyStencilGroup) != 0u) {
		if (mask & DirtyStencilTestEnabled) {
			mask &= ~DirtyStencilTestEnabled;
			cmdbuf.setStencilTestEnable(stencil_test_enabled);
		}
		if (stencil_test_enabled && (mask & DirtyStencilState)) {
			if ((mask & DirtyStencilFrontOps) && (mask & DirtyStencilBackOps) &&
			    stencil_front_ops == stencil_back_ops) {
				mask &= ~(DirtyStencilFrontOps | DirtyStencilBackOps);
				cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eFrontAndBack, stencil_front_ops.fail_op,
				                    stencil_front_ops.pass_op, stencil_front_ops.depth_fail_op,
				                    stencil_front_ops.compare_op);
			} else {
				if (mask & DirtyStencilFrontOps) {
					mask &= ~DirtyStencilFrontOps;
					cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eFront, stencil_front_ops.fail_op,
					                    stencil_front_ops.pass_op, stencil_front_ops.depth_fail_op,
					                    stencil_front_ops.compare_op);
				}
				if (mask & DirtyStencilBackOps) {
					mask &= ~DirtyStencilBackOps;
					cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eBack, stencil_back_ops.fail_op,
					                    stencil_back_ops.pass_op, stencil_back_ops.depth_fail_op,
					                    stencil_back_ops.compare_op);
				}
			}
			if ((mask & DirtyStencilFrontReference) && (mask & DirtyStencilBackReference) &&
			    stencil_front_reference == stencil_back_reference) {
				mask &= ~(DirtyStencilFrontReference | DirtyStencilBackReference);
				cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eFrontAndBack,
				                           stencil_front_reference);
			} else {
				if (mask & DirtyStencilFrontReference) {
					mask &= ~DirtyStencilFrontReference;
					cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eFront,
					                           stencil_front_reference);
				}
				if (mask & DirtyStencilBackReference) {
					mask &= ~DirtyStencilBackReference;
					cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eBack, stencil_back_reference);
				}
			}
			if ((mask & DirtyStencilFrontWriteMask) && (mask & DirtyStencilBackWriteMask) &&
			    stencil_front_write_mask == stencil_back_write_mask) {
				mask &= ~(DirtyStencilFrontWriteMask | DirtyStencilBackWriteMask);
				cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eFrontAndBack,
				                           stencil_front_write_mask);
			} else {
				if (mask & DirtyStencilFrontWriteMask) {
					mask &= ~DirtyStencilFrontWriteMask;
					cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eFront,
					                           stencil_front_write_mask);
				}
				if (mask & DirtyStencilBackWriteMask) {
					mask &= ~DirtyStencilBackWriteMask;
					cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eBack, stencil_back_write_mask);
				}
			}
			if ((mask & DirtyStencilFrontCompareMask) &&
			    (mask & DirtyStencilBackCompareMask) &&
			    stencil_front_compare_mask == stencil_back_compare_mask) {
				mask &= ~(DirtyStencilFrontCompareMask | DirtyStencilBackCompareMask);
				cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eFrontAndBack,
				                             stencil_front_compare_mask);
			} else {
				if (mask & DirtyStencilFrontCompareMask) {
					mask &= ~DirtyStencilFrontCompareMask;
					cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eFront,
					                             stencil_front_compare_mask);
				}
				if (mask & DirtyStencilBackCompareMask) {
					mask &= ~DirtyStencilBackCompareMask;
					cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eBack,
					                             stencil_back_compare_mask);
				}
			}
		}
	}
	if ((mask & DirtyRasterMiscGroup) != 0u) {
		if (mask & DirtyCullMode) {
			mask &= ~DirtyCullMode;
			cmdbuf.setCullMode(cull_mode);
		}
		if (mask & DirtyFrontFace) {
			mask &= ~DirtyFrontFace;
			cmdbuf.setFrontFace(front_face);
		}
		if (mask & DirtyBlendConstants) {
			mask &= ~DirtyBlendConstants;
			cmdbuf.setBlendConstants(blend_constants.data());
		}
		if (mask & DirtyLineWidth) {
			mask &= ~DirtyLineWidth;
			cmdbuf.setLineWidth(line_width);
		}
		if (mask & DirtyFeedbackLoopAspects) {
			mask &= ~DirtyFeedbackLoopAspects;
			if (graphics.attachment_feedback_loop_enabled) {
				cmdbuf.setAttachmentFeedbackLoopEnableEXT(feedback_loop_aspects);
			}
		}
		if (mask & DirtyDepthClipEnabled) {
			mask &= ~DirtyDepthClipEnabled;
			if (graphics.dynamic_depth_clip_enabled) {
				cmdbuf.setDepthClipEnableEXT(depth_clip_enabled);
			}
		}
	}
	dirty_mask = mask;
}

}
