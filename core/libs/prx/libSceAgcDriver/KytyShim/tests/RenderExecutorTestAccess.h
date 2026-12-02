#pragma once

#include "graphics/host_gpu/renderer/pipeline/pipelineStoreTypes.h"
#include "graphics/host_gpu/renderer/render.h"

namespace Libs::Graphics {

struct RenderExecutorTestAccess {
	static void Reset(RenderExecutor& executor) { executor.ResetBindings(); }
	static void BindImage(RenderExecutor& executor, ImageId id, bool storage) {
		executor.BindImage(id, storage);
	}
	static void BindRenderTarget(RenderExecutor& executor, ImageId id) {
		(void)executor.BindRenderTarget(id);
	}
	static void PrepareColorTargets(RenderExecutor& executor, std::span<RenderColorInfo> colors) {
		executor.PrepareGraphicsBindings({}, colors);
	}
	static ImageId ResolveTableSlot(RenderExecutor& executor, const ShaderRecompiler::IR::ImageResource& root,
	                                const ShaderRecompiler::IR::DescriptorValue& value) {
		auto& table = executor.FindTableResolution(root);
		return executor.ResolveTableElement(table, value, ++executor.m_table_prepare_stamp).texture.image_id;
	}
	static bool ReuseTexture(RenderExecutor& executor, TextureDescDerivation& lookup,
	                         TextureBinding& binding) {
		return executor.ReuseTextureLookup(lookup, binding);
	}
	static size_t RingSets(const RenderExecutor&, const PreparedBindings& prepared) {
		return static_cast<const RenderExecutor::TableBindingState*>(prepared.table_state)->ring.size();
	}
	static bool AllocateFixedTableRing(RenderExecutor& executor, uint64_t key, uint64_t stamp,
	                                   uint64_t tick, vk::DescriptorSetLayout layout) {
		auto& state = executor.m_table_states[key];
		state.last_prepared = stamp;
		auto* ring = executor.AcquireTableRingSet(state, layout, 1, 1);
		if (ring == nullptr) return false;
		ring->tick = tick;
		return true;
	}
	static size_t FixedTableRingCount(RenderExecutor& executor, uint64_t key) {
		return executor.m_table_states.at(key).ring.size();
	}
	static void FinishFixedTablePreparations(RenderExecutor& executor, uint64_t stamp) {
		executor.m_table_reset_stamp = stamp;
	}
	static size_t TableStates(const RenderExecutor& executor) { return executor.m_table_states.size(); }
	static bool   RuntimeTablesFit(RenderExecutor& executor, const ShaderStageRuntime& stage) {
		return executor.RuntimeTablesFit(stage);
	}
	static vk::DescriptorSet RuntimeTableSet(const RenderExecutor& executor) { return executor.m_runtime_table_set; }
	using RuntimeTableStats = RenderExecutor::RuntimeTableStats;
	static RuntimeTableStats RuntimeStats(const RenderExecutor& executor) { return executor.m_runtime_stats; }
	static size_t            RuntimeAlwaysCount(const RenderExecutor& executor) {
		return executor.m_runtime_last_state != nullptr ? executor.m_runtime_last_state->always.size() : 0u;
	}
	static size_t FixedPendingCount(const RenderExecutor&, const PreparedBindings& prepared) {
		return prepared.table_state != nullptr
		           ? static_cast<const RenderExecutor::TableBindingState*>(prepared.table_state)->watch.Pending()
		           : 0u;
	}
	static size_t FixedAlwaysCount(const RenderExecutor&, const PreparedBindings& prepared) {
		return prepared.table_state != nullptr
		           ? static_cast<const RenderExecutor::TableBindingState*>(prepared.table_state)->always.size()
		           : 0u;
	}
	static uint64_t FixedCandidates(const RenderExecutor& executor) { return executor.m_table_stats.candidates; }
	static size_t            RuntimeStates(const RenderExecutor& executor) { return executor.m_runtime_states.size(); }
	static std::vector<vk::DescriptorImageInfo> RuntimeInfos(const RenderExecutor& executor) {
		return executor.m_runtime_last_state != nullptr ? executor.m_runtime_last_state->infos
		                                                : std::vector<vk::DescriptorImageInfo> {};
	}
	static void RenewRuntimeSlotImage(RenderExecutor& executor, TextureCache& cache, uint32_t slot) {
		auto* state  = const_cast<RenderExecutor::RuntimeTableState*>(executor.m_runtime_last_state);
		auto& pinned = state->pinned[slot];
		cache.UnpinImage(pinned);
		Image::change_journal.Push(pinned.id.index);
		pinned.serial ^= 1u;
	}
	static std::vector<ImageId> RuntimeImages(const RenderExecutor& executor) {
		std::vector<ImageId> images;
		if (executor.m_runtime_last_state == nullptr) return images;
		for (const auto* element: executor.m_runtime_last_state->elements) {
			images.push_back(element != nullptr ? element->texture.image_id : ImageId {});
		}
		return images;
	}
	static size_t TableStateBytesTotal(const RenderExecutor& executor) {
		size_t bytes = 0;
		for (const auto& [program, state]: executor.m_table_states) bytes += RenderExecutor::TableStateBytes(state);
		return bytes;
	}
	static size_t TableStateBytes(size_t values, size_t slots, uint64_t set_descriptors, size_t ring,
	                              uint64_t ring_descriptors, uint32_t watched) {
		RenderExecutor::TableBindingState state;
		state.values.resize(values);
		state.slot_infos.resize(slots);
		if (set_descriptors != 0) {
			state.slot_set = vk::DescriptorSet(reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(1)));
			state.slot_set_descriptors = set_descriptors;
		}
		state.ring.resize(ring);
		for (auto& entry: state.ring) entry.descriptors = ring_descriptors;
		state.watch.Begin(watched);
		return RenderExecutor::TableStateBytes(state);
	}
};

}
