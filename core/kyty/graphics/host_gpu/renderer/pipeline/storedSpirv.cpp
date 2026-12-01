#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreTypes.h"

#include "common/logging/log.h"

#include <fmt/format.h>

#include <unordered_map>

namespace Libs::Graphics {

namespace {

constexpr uint32_t SpirvMagic        = 0x07230203u;
constexpr uint32_t SpirvHeaderWords  = 5;
constexpr uint32_t OpEntryPoint      = 15;
constexpr uint32_t OpTypeInt         = 21;
constexpr uint32_t OpConstant        = 43;
constexpr uint32_t OpConstantNull    = 46;
constexpr uint32_t OpDecorate        = 71;
constexpr uint32_t OpSelect          = 169;
constexpr uint32_t OpINotEqual       = 171;
constexpr uint32_t OpBitwiseAnd      = 199;
constexpr uint32_t DecorationSet     = 34;
constexpr uint32_t ExecutionFragment = 4;

template <typename Visit>
bool ForEachInstruction(std::span<const uint32_t> code, Visit&& visit) {
	if (code.size() < SpirvHeaderWords || code[0] != SpirvMagic) return false;
	for (size_t at = SpirvHeaderWords; at < code.size();) {
		const uint32_t count = code[at] >> 16u;
		if (count == 0 || at + count > code.size()) return false;
		visit(at, code[at] & 0xffffu, count);
		at += count;
	}
	return true;
}

}

std::vector<uint32_t> FragmentStageSpirv(std::span<const uint32_t> code) {
	bool fragment = false;
	if (!ForEachInstruction(code, [&](size_t at, uint32_t opcode, uint32_t count) {
		    fragment |= opcode == OpEntryPoint && count > 1 && code[at + 1] == ExecutionFragment;
	    }) ||
	    !fragment) {
		return {};
	}
	std::vector<uint32_t> moved(code.begin(), code.end());
	(void)ForEachInstruction(code, [&](size_t at, uint32_t opcode, uint32_t count) {
		if (opcode == OpDecorate && count == 4 && code[at + 2] == DecorationSet &&
		    code[at + 3] == PreRasterizationDescriptorSet) {
			moved[at + 3] = FragmentDescriptorSet;
		}
	});
	return moved;
}

std::vector<uint32_t> SimplifyRedundantActiveMaskSelectSpirv(std::span<const uint32_t> code) {
	if (code.size() < SpirvHeaderWords || code[0] != SpirvMagic) return {};
	const uint32_t bound = code[3];
	if (bound == 0 || bound > (1u << 24u)) return {};

	struct BinaryOperands {
		uint32_t first  = 0;
		uint32_t second = 0;
	};
	struct SelectInfo {
		uint32_t condition = 0;
		uint32_t on_true   = 0;
	};

	uint32_t                   u32_type = 0;
	std::vector<uint8_t>       is_zero(bound, 0);
	std::vector<uint32_t>      nonzero_of(bound, 0);
	std::vector<SelectInfo>    select_def(bound);
	std::vector<BinaryOperands> and_def(bound);
	std::unordered_map<size_t, uint32_t> matches;

	const bool valid = ForEachInstruction(code, [&](size_t at, uint32_t opcode, uint32_t count) {
		if (opcode == OpTypeInt && count == 4 && code[at + 2] == 32 && code[at + 3] == 0) {
			if (u32_type == 0) u32_type = code[at + 1];
			return;
		}
		if (u32_type == 0) return;
		if (opcode == OpConstant && count == 4 && code[at + 1] == u32_type && code[at + 3] == 0) {
			const uint32_t id = code[at + 2];
			if (id < bound) is_zero[id] = 1;
			return;
		}
		if (opcode == OpConstantNull && count == 3 && code[at + 1] == u32_type) {
			const uint32_t id = code[at + 2];
			if (id < bound) is_zero[id] = 1;
			return;
		}
		if (opcode == OpINotEqual && count == 5) {
			const uint32_t id = code[at + 2];
			const uint32_t a  = code[at + 3];
			const uint32_t b  = code[at + 4];
			if (id < bound && a < bound && b < bound) {
				if (is_zero[a] && !is_zero[b]) {
					nonzero_of[id] = b;
				} else if (is_zero[b] && !is_zero[a]) {
					nonzero_of[id] = a;
				}
			}
			return;
		}
		if (opcode == OpBitwiseAnd && count == 5 && code[at + 1] == u32_type) {
			const uint32_t id = code[at + 2];
			const uint32_t a  = code[at + 3];
			const uint32_t b  = code[at + 4];
			if (id < bound && a < bound && b < bound) and_def[id] = {a, b};
			return;
		}
		if (opcode == OpSelect && count == 6 && code[at + 1] == u32_type) {
			const uint32_t id   = code[at + 2];
			const uint32_t cond = code[at + 3];
			const uint32_t obj1 = code[at + 4];
			const uint32_t obj2 = code[at + 5];
			if (id >= bound || cond >= bound || obj1 >= bound || obj2 >= bound) return;
			if (obj2 != 0 && nonzero_of[cond] == obj2) {
				const auto& ab   = and_def[obj1];
				uint32_t    mask = 0;
				if (ab.first == obj2) {
					mask = ab.second;
				} else if (ab.second == obj2) {
					mask = ab.first;
				}
				if (mask != 0 && mask < bound) {
					if (select_def[mask].condition == cond && select_def[mask].on_true != 0) {
						mask = select_def[mask].on_true;
					}
					matches.emplace(at, mask);
					and_def[id] = {obj2, mask};
					return;
				}
			}
			select_def[id] = {cond, obj1};
		}
	});
	if (!valid || matches.empty()) return {};

	std::vector<uint32_t> rewritten;
	rewritten.reserve(code.size() - matches.size());
	rewritten.insert(rewritten.end(), code.begin(), code.begin() + SpirvHeaderWords);
	(void)ForEachInstruction(code, [&](size_t at, uint32_t, uint32_t count) {
		if (const auto found = matches.find(at); found != matches.end()) {
			rewritten.push_back((5u << 16u) | OpBitwiseAnd);
			rewritten.push_back(u32_type);
			rewritten.push_back(code[at + 2]);
			rewritten.push_back(code[at + 5]);
			rewritten.push_back(found->second);
			return;
		}
		const auto begin = code.begin() + static_cast<std::ptrdiff_t>(at);
		rewritten.insert(rewritten.end(), begin, begin + static_cast<std::ptrdiff_t>(count));
	});
	return rewritten;
}

bool SplitDescriptorSets(const GraphicContext& graphics) {
	return graphics.pipeline_library_enabled;
}

vk::ShaderModule CompileStageSPV(std::span<const uint32_t> code, vk::Device device, bool split) {
	const auto                    simplified = SimplifyRedundantActiveMaskSelectSpirv(code);
	const std::span<const uint32_t> active = simplified.empty() ? code : std::span<const uint32_t>(simplified);
	if (!split) return CompileSPV(active, device);
	const auto fragment = FragmentStageSpirv(active);
	return CompileSPV(fragment.empty() ? active : std::span<const uint32_t>(fragment), device);
}

std::shared_ptr<const StoreFile> StoreFile::Open(const std::filesystem::path& path) {
	auto file = std::make_shared<StoreFile>();
	if (!file->m_file.Open(path, Common::File::Mode::Read) || file->m_file.IsInvalid()) return nullptr;
	return file;
}

bool StoreFile::Read(uint64_t offset, std::span<uint8_t> bytes) const {
	std::scoped_lock lock(m_mutex);
	uint32_t read = 0;
	if (bytes.size() > UINT32_MAX || !m_file.Seek(offset)) return false;
	m_file.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
	return read == bytes.size();
}

vk::ShaderModule StoredSpirv::Acquire(vk::Device device) {
	std::scoped_lock lock(m_mutex);
	if (m_users != 0) {
		m_users++;
		return m_module;
	}
	std::vector<uint8_t>  frame(m_size);
	std::vector<uint32_t> spirv;
	if (m_file == nullptr || m_decode == nullptr || !m_file->Read(m_offset, frame) ||
	    !m_decode(frame, m_checksum, m_plain, spirv)) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader cache: the stored module at offset {} could not be read again from the shader store\n", m_offset));
		return nullptr;
	}
	m_module = CompileStageSPV(spirv, device, m_split);
	if (m_module) m_users = 1;
	return m_module;
}

void StoredSpirv::Release(vk::Device device) {
	std::scoped_lock lock(m_mutex);
	if (m_users == 0 || --m_users != 0) return;
	device.destroyShaderModule(m_module, nullptr);
	m_module = nullptr;
}

uint32_t StoredSpirv::Users() const {
	std::scoped_lock lock(m_mutex);
	return m_users;
}

bool HasShaderModule(const ShaderModule& module) {
	return module.module || module.stored != nullptr;
}

vk::ShaderModule AcquireShaderModule(vk::Device device, const ShaderModule& module) {
	if (module.module || module.stored == nullptr) return module.module;
	return module.stored->Acquire(device);
}

void ReleaseShaderModule(vk::Device device, const ShaderModule& module) {
	if (!module.module && module.stored != nullptr) module.stored->Release(device);
}

}
