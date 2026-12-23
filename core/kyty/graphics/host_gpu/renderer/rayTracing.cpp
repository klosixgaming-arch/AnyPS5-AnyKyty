#include "graphics/host_gpu/renderer/rayTracing.h"

#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"

namespace Libs::Graphics {


RayTracing::RayTracing(RenderContext& context)
    : m_graphics(context.GetGraphics()), m_scheduler(context.GetCommandScheduler()),
      m_buffer_cache(context.GetBufferCache()), m_context(context),
      m_arena(context.GetGraphics(), context.GetCommandScheduler()) {
	InitializeSlots();
}

RayTracing::~RayTracing() {
	DestroySlots();
}


vk::DeviceAddress RayTracing::Prepare(uint64_t tlas, uint64_t frame, uint64_t shader_hash) {
	m_context.NoteOperation(0, true);
	if (!m_enabled) {
		return 0;
	}
	m_context.PrepareBda(false, true, BdaWriteTracking::Unknown,
	                     {.reason = BdaFullSyncReason::NativeRayQuery, .shader_hash = shader_hash});

	TlasSource source;
	source.layout[3] = PsrHeaderLayout;
	source.header    = tlas;
	Prepare(m_scheduler.Current().Handle(), 0, source, {}, frame, 0);
	return m_context_address;
}

void RayTracing::RunGarbageCollector() {
	if (!m_enabled || !m_slots_initialized.load(std::memory_order_acquire)) {
		return;
	}
	Common::LockGuard lock(m_mutex);
	DestroyRetired();
}

}
