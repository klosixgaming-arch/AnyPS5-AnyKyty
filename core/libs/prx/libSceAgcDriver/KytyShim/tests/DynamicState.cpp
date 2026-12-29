#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/dynamicState.h"

#include <cstdio>
#include <cstdlib>

namespace {

using Libs::Graphics::CommandRecorder;
using Libs::Graphics::CommandStream;
using Libs::Graphics::DynamicState;
using Libs::Graphics::GraphicContext;
using Libs::Graphics::StencilOps;

void Require(bool condition, const char* what) {
	if (condition) return;
	std::fprintf(stderr, "kyty_shim_dynamic_state: FAILED: %s\n", what);
	std::exit(1);
}

void SkipsDisabledAndEmitsOnEnable() {
	GraphicContext  graphics {};
	CommandStream   stream;
	CommandRecorder recorder(&stream);
	DynamicState    state;
	state.num_viewports = 1;
	state.num_scissors  = 1;
	state.Invalidate();

	state.Commit(graphics, recorder);
	const auto after_initial = stream.CommandCount();
	Require(after_initial > 0, "initial commit emits enabled dynamic state");
	Require((state.dirty_mask & DynamicState::DirtyDepthBias) != 0u,
	        "disabled depth bias remains dirty");
	Require((state.dirty_mask & DynamicState::DirtyStencilState) == DynamicState::DirtyStencilState,
	        "disabled stencil state remains dirty");

	state.Commit(graphics, recorder);
	Require(stream.CommandCount() == after_initial, "repeat commit emits nothing while disabled");

	state.SetDepthBias(1.5f, 0.25f, 2.0f);
	const StencilOps front_ops {vk::StencilOp::eKeep, vk::StencilOp::eReplace,
	                            vk::StencilOp::eKeep, vk::CompareOp::eEqual};
	state.SetStencilOps(front_ops, front_ops);
	state.SetStencilReferences(0x5au, 0x5au);
	state.SetStencilWriteMasks(0xffu, 0xffu);
	state.SetStencilCompareMasks(0x0fu, 0x0fu);
	state.Commit(graphics, recorder);
	Require(stream.CommandCount() == after_initial,
	        "updating disabled depth bias and stencil emits nothing");

	state.SetDepthBiasEnabled(true);
	state.Commit(graphics, recorder);
	Require(stream.CommandCount() == after_initial + 2u,
	        "enabling depth bias emits enable and deferred bias");
	Require((state.dirty_mask & DynamicState::DirtyDepthBias) == 0u,
	        "enabling depth bias clears dirty bit");

	const auto before_stencil_match = stream.CommandCount();
	state.SetStencilTestEnabled(true);
	state.Commit(graphics, recorder);
	Require(stream.CommandCount() == before_stencil_match + 5u,
	        "enabling matching stencil emits enable and four combined calls");
	Require((state.dirty_mask & DynamicState::DirtyStencilState) == 0u,
	        "enabling stencil clears stencil dirty bits");

	state.SetStencilTestEnabled(false);
	state.SetDepthBiasEnabled(false);
	const auto before_disable = stream.CommandCount();
	state.Commit(graphics, recorder);
	Require(stream.CommandCount() == before_disable + 2u,
	        "disabling emits only the two enable toggles");

	const StencilOps back_ops {vk::StencilOp::eZero, vk::StencilOp::eIncrementAndClamp,
	                           vk::StencilOp::eKeep, vk::CompareOp::eNotEqual};
	state.SetStencilOps(front_ops, back_ops);
	state.SetStencilReferences(0x5au, 0x22u);
	state.SetStencilWriteMasks(0xffu, 0x44u);
	state.SetStencilCompareMasks(0x0fu, 0x66u);
	const auto before_diff_disabled = stream.CommandCount();
	state.Commit(graphics, recorder);
	Require(stream.CommandCount() == before_diff_disabled,
	        "updating differing back stencil face while disabled emits nothing");

	state.SetStencilTestEnabled(true);
	state.Commit(graphics, recorder);
	Require(stream.CommandCount() == before_diff_disabled + 5u,
	        "enabling back-only stencil delta emits enable plus four back calls");
	Require((state.dirty_mask & DynamicState::DirtyStencilState) == 0u,
	        "enabling back-only stencil delta clears all stencil dirty bits");

	state.SetStencilTestEnabled(false);
	state.Commit(graphics, recorder);
	const StencilOps front_ops2 {vk::StencilOp::eInvert, vk::StencilOp::eKeep,
	                             vk::StencilOp::eReplace, vk::CompareOp::eGreater};
	state.SetStencilOps(front_ops2, front_ops);
	state.SetStencilReferences(0x11u, 0x33u);
	state.SetStencilWriteMasks(0x22u, 0x55u);
	state.SetStencilCompareMasks(0x44u, 0x77u);
	const auto before_both_diff = stream.CommandCount();
	state.Commit(graphics, recorder);
	Require(stream.CommandCount() == before_both_diff,
	        "updating both differing stencil faces while disabled emits nothing");

	state.SetStencilTestEnabled(true);
	state.Commit(graphics, recorder);
	Require(stream.CommandCount() == before_both_diff + 9u,
	        "enabling both differing stencil faces emits enable plus front and back calls");
	Require((state.dirty_mask & DynamicState::DirtyStencilState) == 0u,
	        "enabling both differing stencil faces clears all stencil dirty bits");

	graphics.depth_bias_control_enabled = true;
	state.SetDepthBiasEnabled(true);
	state.SetDepthBias(1.5f, 0.25f, 2.0f, false);
	state.Commit(graphics, recorder);
	const auto after_bias_float = stream.CommandCount();
	state.SetDepthBias(1.5f, 0.25f, 2.0f, true);
	Require((state.dirty_mask & DynamicState::DirtyDepthBias) != 0u,
	        "switching depth bias unorm mode must mark depth bias dirty");
	state.Commit(graphics, recorder);
	Require(stream.CommandCount() == after_bias_float + 1u,
	        "committing unorm depth bias emits depth bias command");
	Require((state.dirty_mask & DynamicState::DirtyDepthBias) == 0u,
	        "committing unorm depth bias clears dirty bit");

	DynamicState copy;
	copy.Assign(state);
	Require(copy.depth_bias_unorm, "Assign must preserve depth_bias_unorm");
}

}

int main() {
	SkipsDisabledAndEmitsOnEnable();
	std::printf("kyty_shim_dynamic_state: ok\n");
	return 0;
}
