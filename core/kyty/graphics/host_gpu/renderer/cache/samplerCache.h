#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SAMPLERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SAMPLERCACHE_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/threads.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/shaderBindings.h"

#include <array>
#include <cstddef>
#include <unordered_map>

namespace Libs::Graphics {

struct GraphicContext;

class SamplerCache {
public:
	explicit SamplerCache(GraphicContext& graphics): m_graphics(graphics) {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	}
	~SamplerCache();
	KYTY_CLASS_NO_COPY(SamplerCache);

	vk::Sampler GetSampler(const ShaderSamplerResource& r, bool integer_border, bool depth_compare);

private:
	using SamplerKey = std::array<uint32_t, 5>;

	static uint64_t HashKey(const SamplerKey& key) noexcept {
		uint64_t h = (uint64_t {key[0]} | (uint64_t {key[1]} << 32u)) ^
		             ((uint64_t {key[2]} | (uint64_t {key[3]} << 32u)) * 0x9e3779b97f4a7c15ull) ^
		             (uint64_t {key[4]} * 0xbf58476d1ce4e5b9ull);
		h ^= h >> 30u;
		h *= 0xbf58476d1ce4e5b9ull;
		return h ^ (h >> 27u);
	}

	struct SamplerKeyHash {
		std::size_t operator()(const SamplerKey& key) const noexcept {
			return static_cast<std::size_t>(HashKey(key));
		}
	};

	static constexpr size_t FastCacheSize = 64;
	struct FastEntry {
		SamplerKey  key {};
		vk::Sampler sampler = nullptr;
	};

	GraphicContext&                                             m_graphics;
	std::array<FastEntry, FastCacheSize>                        m_fast_cache {};
	std::unordered_map<SamplerKey, vk::Sampler, SamplerKeyHash> m_samplers;
};

}

#endif
