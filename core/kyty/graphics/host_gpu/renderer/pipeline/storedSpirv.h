#pragma once

#include "common/file.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace Libs::Graphics {

struct ShaderModule;
struct GraphicContext;

inline constexpr uint32_t PreRasterizationDescriptorSet = 0;
inline constexpr uint32_t FragmentDescriptorSet         = 2;

[[nodiscard]] bool                  SplitDescriptorSets(const GraphicContext& graphics);
[[nodiscard]] std::vector<uint32_t> FragmentStageSpirv(std::span<const uint32_t> code);
[[nodiscard]] std::vector<uint32_t> SimplifyRedundantActiveMaskSelectSpirv(std::span<const uint32_t> code);
[[nodiscard]] vk::ShaderModule      CompileStageSPV(std::span<const uint32_t> code, vk::Device device, bool split);

class StoreFile {
public:
	[[nodiscard]] static std::shared_ptr<const StoreFile> Open(const std::filesystem::path& path);
#if defined(_WIN32)
	explicit StoreFile(void* handle): m_handle(handle) {}
#else
	explicit StoreFile(int fd): m_fd(fd) {}
#endif
	~StoreFile();
	StoreFile(const StoreFile&)            = delete;
	StoreFile& operator=(const StoreFile&) = delete;

	[[nodiscard]] bool Read(uint64_t offset, std::span<uint8_t> bytes) const;

private:
#if defined(_WIN32)
	void* m_handle = nullptr;
#else
	int   m_fd     = -1;
#endif
};

class StoredSpirv;

class SpirvSpill: public std::enable_shared_from_this<SpirvSpill> {
public:
	[[nodiscard]] static std::shared_ptr<SpirvSpill> Open(const std::filesystem::path& directory);
#if defined(_WIN32)
	explicit SpirvSpill(void* handle): m_handle(handle) {}
#else
	explicit SpirvSpill(int fd): m_fd(fd) {}
#endif
	~SpirvSpill();
	SpirvSpill(const SpirvSpill&)            = delete;
	SpirvSpill& operator=(const SpirvSpill&) = delete;

	[[nodiscard]] std::shared_ptr<StoredSpirv> Keep(std::span<const uint32_t> spirv, bool split);
	[[nodiscard]] bool Read(uint64_t offset, std::span<uint8_t> bytes) const;
	[[nodiscard]] uint64_t Bytes() const { return m_end.load(std::memory_order_relaxed); }

private:
#if defined(_WIN32)
	void*                 m_handle = nullptr;
#else
	int                   m_fd = -1;
#endif
	std::atomic<uint64_t> m_end {0};
};

class StoredSpirv {
public:
	using Decode = bool (*)(std::span<const uint8_t> frame, uint64_t checksum, bool plain, std::vector<uint32_t>& spirv);

	StoredSpirv(std::shared_ptr<const StoreFile> file, uint64_t offset, uint32_t size, uint64_t checksum, bool plain,
	            Decode decode, bool split)
	    : m_file(std::move(file)), m_offset(offset), m_size(size), m_checksum(checksum), m_plain(plain),
	      m_split(split), m_decode(decode) {}
	StoredSpirv(std::shared_ptr<const SpirvSpill> spill, uint64_t offset, uint32_t size, uint64_t checksum, Decode decode,
	            bool split)
	    : m_spill(std::move(spill)), m_offset(offset), m_size(size), m_checksum(checksum), m_split(split),
	      m_decode(decode) {}
	StoredSpirv(const StoredSpirv&)            = delete;
	StoredSpirv& operator=(const StoredSpirv&) = delete;

	vk::ShaderModule Acquire(vk::Device device);
	void             Release(vk::Device device);
	[[nodiscard]] uint32_t Users() const;

private:
	mutable std::mutex                m_mutex;
	std::shared_ptr<const StoreFile>  m_file;
	std::shared_ptr<const SpirvSpill> m_spill;
	uint64_t                         m_offset   = 0;
	uint32_t                         m_size     = 0;
	uint64_t                         m_checksum = 0;
	bool                             m_plain    = false;
	bool                             m_split    = false;
	Decode                           m_decode   = nullptr;
	vk::ShaderModule                 m_module   = nullptr;
	uint32_t                         m_users    = 0;
};

[[nodiscard]] bool HasShaderModule(const ShaderModule& module);
vk::ShaderModule   AcquireShaderModule(vk::Device device, const ShaderModule& module);
void               ReleaseShaderModule(vk::Device device, const ShaderModule& module);

class ShaderModuleUse {
public:
	ShaderModuleUse(vk::Device device, const ShaderModule& module)
	    : m_device(device), m_module(&module), m_handle(AcquireShaderModule(device, module)) {}
	ShaderModuleUse(const ShaderModuleUse&)            = delete;
	ShaderModuleUse& operator=(const ShaderModuleUse&) = delete;
	~ShaderModuleUse() {
		if (m_handle) ReleaseShaderModule(m_device, *m_module);
	}
	[[nodiscard]] vk::ShaderModule Get() const { return m_handle; }

private:
	vk::Device          m_device;
	const ShaderModule* m_module;
	vk::ShaderModule    m_handle;
};

}
