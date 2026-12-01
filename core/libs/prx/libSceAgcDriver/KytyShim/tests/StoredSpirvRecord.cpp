#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreFormat.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"

#include <xxhash.h>
#include <zstd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;

bool g_failed = false;

void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "FAILED: %s\n", message);
		g_failed = true;
	}
}

std::vector<uint8_t> Framed(const std::vector<uint8_t>& record) {
	std::vector<uint8_t> bytes(sizeof(ShaderStoreFormat::Frame) + ZSTD_compressBound(record.size()));
	const auto size = ZSTD_compress(bytes.data() + sizeof(ShaderStoreFormat::Frame),
	                                bytes.size() - sizeof(ShaderStoreFormat::Frame), record.data(), record.size(), 3);
	if (ZSTD_isError(size)) return {};
	const ShaderStoreFormat::Frame frame {.compressed_size = static_cast<uint32_t>(size),
	                                      .raw_size        = static_cast<uint32_t>(record.size()),
	                                      .checksum = XXH3_64bits(bytes.data() + sizeof(ShaderStoreFormat::Frame), size)};
	std::memcpy(bytes.data(), &frame, sizeof(frame));
	bytes.resize(sizeof(frame) + size);
	return bytes;
}

uint64_t Checksum(const std::vector<uint8_t>& frame) {
	ShaderStoreFormat::Frame header;
	std::memcpy(&header, frame.data(), sizeof(header));
	return header.checksum;
}

}

extern "C" int RunKytyStoredSpirvRecordTest() {
	ShaderModule module;
	module.id               = 0x1234;
	module.info.stage       = ShaderType::Compute;
	module.info.shader_hash = 0x5678;
	const std::vector<uint32_t> spirv {0x07230203u, 0x00010600u, 0, 17, 0, 0x00020011u, 1};
	const std::vector<uint32_t> plain {0x07230203u, 0x00010600u, 0, 9, 0};
	ShaderRecompiler::IR::ResourcePlan plan;
	std::vector<uint8_t>               record;
	Check(EncodeModuleRecord(ShaderType::Compute, 0x5678, 4, {1, 2}, plan, module, spirv, plain, record),
	      "a module record is encoded");
	const auto frame = Framed(record);
	Check(!frame.empty(), "a module record is framed");
	const auto checksum = Checksum(frame);

	std::vector<uint32_t> decoded;
	Check(DecodeStoredSpirv(frame, checksum, false, decoded) && decoded == spirv,
	      "the module's SPIR-V is decoded from its frame");
	Check(DecodeStoredSpirv(frame, checksum, true, decoded) && decoded == plain,
	      "the plain SPIR-V is decoded from its frame");
	Check(!DecodeStoredSpirv(frame, checksum ^ 1u, false, decoded),
	      "a frame whose checksum differs from the one seen at load is refused");

	std::vector<uint8_t> no_plain_record;
	Check(EncodeModuleRecord(ShaderType::Compute, 0x5678, 4, {}, plan, module, spirv, {}, no_plain_record),
	      "a module record without plain SPIR-V is encoded");
	const auto no_plain = Framed(no_plain_record);
	Check(!DecodeStoredSpirv(no_plain, Checksum(no_plain), true, decoded), "a module without plain SPIR-V gives none");

	auto damaged = frame;
	damaged.back() ^= 0x5au;
	Check(!DecodeStoredSpirv(damaged, checksum, false, decoded), "a damaged frame is refused");
	Check(!DecodeStoredSpirv(std::span(frame).first(frame.size() - 1), checksum, false, decoded),
	      "a truncated frame is refused");
	Check(!DecodeStoredSpirv(std::span(frame).first(4), checksum, false, decoded),
	      "a frame shorter than its header is refused");

	std::vector<uint8_t> pipeline_record {static_cast<uint8_t>(ShaderStoreFormat::Record::GraphicsPipeline), 0, 0, 0};
	const auto pipeline = Framed(pipeline_record);
	Check(!DecodeStoredSpirv(pipeline, Checksum(pipeline), false, decoded), "a pipeline record has no SPIR-V");

	const auto path = std::filesystem::temp_directory_path() /
	                  ("kyty-stored-spirv-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
	const std::vector<uint8_t> header(38, 0x5a);
	{
		std::ofstream file(path, std::ios::binary | std::ios::trunc);
		file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
		file.write(reinterpret_cast<const char*>(pipeline.data()), static_cast<std::streamsize>(pipeline.size()));
		file.write(reinterpret_cast<const char*>(frame.data()), static_cast<std::streamsize>(frame.size()));
	}
	const uint64_t offset = header.size() + pipeline.size();
	if (const auto store = StoreFile::Open(path); store == nullptr) {
		Check(false, "the store file opens for reading");
	} else {
		std::vector<uint8_t> read(frame.size());
		Check(store->Read(offset, read) && read == frame, "a frame is read again at its offset in the store");
		Check(DecodeStoredSpirv(read, checksum, false, decoded) && decoded == spirv,
		      "the SPIR-V read again from the store is the one that was stored");
		std::filesystem::resize_file(path, offset + frame.size() / 2);
		Check(!store->Read(offset, read), "a frame cut by a truncated store is not read");
		std::vector<uint8_t> beyond(16);
		Check(!store->Read(offset + frame.size() * 4, beyond), "a read past the end of the store fails");
	}
	std::error_code error;
	std::filesystem::remove(path, error);
	Check(StoreFile::Open(path) == nullptr, "a missing store file does not open");

	{
		constexpr uint32_t SpirvMagic        = 0x07230203u;
		constexpr uint32_t OpTypeVoid        = 19;
		constexpr uint32_t OpTypeBool        = 20;
		constexpr uint32_t OpTypeInt         = 21;
		constexpr uint32_t OpConstant        = 43;
		constexpr uint32_t OpSelect          = 169;
		constexpr uint32_t OpINotEqual       = 171;
		constexpr uint32_t OpBitwiseAnd      = 199;
		constexpr uint32_t U32               = 1;
		constexpr uint32_t Bool              = 2;
		constexpr uint32_t Zero              = 3;
		constexpr uint32_t Active            = 4;
		constexpr uint32_t Mask              = 5;
		constexpr uint32_t Other             = 6;
		constexpr uint32_t Cond              = 7;
		constexpr uint32_t Inner             = 8;
		constexpr uint32_t AndVal            = 9;
		constexpr uint32_t Out               = 10;

		const std::vector<uint32_t> direct_spv {
		    SpirvMagic, 0x00010300u, 0, 16, 0,
		    (4u << 16u) | OpTypeInt, U32, 32, 0,
		    (2u << 16u) | OpTypeBool, Bool,
		    (2u << 16u) | OpTypeVoid, 11,
		    (4u << 16u) | OpConstant, U32, Zero, 0,
		    (4u << 16u) | OpConstant, U32, Active, 1,
		    (4u << 16u) | OpConstant, U32, Mask, 2,
		    (5u << 16u) | OpINotEqual, Bool, Cond, Zero, Active,
		    (5u << 16u) | OpBitwiseAnd, U32, AndVal, Active, Mask,
		    (6u << 16u) | OpSelect, U32, Out, Cond, AndVal, Active,
		};
		const auto direct_out = SimplifyRedundantActiveMaskSelectSpirv(direct_spv);
		Check(direct_out.size() == direct_spv.size() - 1,
		      "direct active-mask select folds to a 5-word bitwise-and instruction");
		if (direct_out.size() >= 5) {
			const size_t tail = direct_out.size() - 5;
			Check(direct_out[tail] == ((5u << 16u) | OpBitwiseAnd) && direct_out[tail + 1] == U32 &&
			          direct_out[tail + 2] == Out && direct_out[tail + 3] == Active && direct_out[tail + 4] == Mask,
			      "folded instruction computes Active & Mask directly");
		}

		const std::vector<uint32_t> nested_spv {
		    SpirvMagic, 0x00010300u, 0, 16, 0,
		    (4u << 16u) | OpTypeInt, U32, 32, 0,
		    (2u << 16u) | OpTypeBool, Bool,
		    (4u << 16u) | OpConstant, U32, Zero, 0,
		    (4u << 16u) | OpConstant, U32, Active, 1,
		    (4u << 16u) | OpConstant, U32, Mask, 2,
		    (4u << 16u) | OpConstant, U32, Other, 3,
		    (5u << 16u) | OpINotEqual, Bool, Cond, Zero, Active,
		    (6u << 16u) | OpSelect, U32, Inner, Cond, Mask, Other,
		    (5u << 16u) | OpBitwiseAnd, U32, AndVal, Active, Inner,
		    (6u << 16u) | OpSelect, U32, Out, Cond, AndVal, Active,
		};
		const auto nested_out = SimplifyRedundantActiveMaskSelectSpirv(nested_spv);
		Check(nested_out.size() == nested_spv.size() - 1,
		      "nested active-mask select folds directly to inner mask");
		if (nested_out.size() >= 5) {
			const size_t tail = nested_out.size() - 5;
			Check(nested_out[tail] == ((5u << 16u) | OpBitwiseAnd) && nested_out[tail + 1] == U32 &&
			          nested_out[tail + 2] == Out && nested_out[tail + 3] == Active && nested_out[tail + 4] == Mask,
			      "nested select folds to Active & inner Mask");
		}

		const std::vector<uint32_t> unrelated_spv {
		    SpirvMagic, 0x00010300u, 0, 16, 0,
		    (4u << 16u) | OpTypeInt, U32, 32, 0,
		    (2u << 16u) | OpTypeBool, Bool,
		    (4u << 16u) | OpConstant, U32, Zero, 0,
		    (4u << 16u) | OpConstant, U32, Active, 1,
		    (4u << 16u) | OpConstant, U32, Mask, 2,
		    (4u << 16u) | OpConstant, U32, Other, 3,
		    (5u << 16u) | OpINotEqual, Bool, Cond, Zero, Active,
		    (5u << 16u) | OpBitwiseAnd, U32, AndVal, Active, Mask,
		    (6u << 16u) | OpSelect, U32, Out, Cond, AndVal, Other,
		};
		Check(SimplifyRedundantActiveMaskSelectSpirv(unrelated_spv).empty(),
		      "non-matching select passes through without allocation");
	}

	if (g_failed) return 1;
	std::puts("kyty_shim_stored_spirv_record: ok");
	return 0;
}
