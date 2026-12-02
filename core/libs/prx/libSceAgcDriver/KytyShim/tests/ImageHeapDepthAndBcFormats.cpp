#include "RenderExecutorTestAccess.h"
#include "TestVulkanDevice.h"
#include "common/alignment.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/guestMappingSpace.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "prx/libkernel/include/Api.hpp"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::ImageHeapReadsHelpers {
ImageId       ImageOf(const ImageHeap& heap, uint32_t slot);
const Buffer* SlotBuffer(const ImageHeap& heap, uint64_t address);
void          Fill(ImageHeap& heap, CommandBuffer& command);
}

namespace {

using namespace Libs::Graphics;
namespace IR     = ShaderRecompiler::IR;
namespace RC     = ShaderRecompiler;
namespace Memory = Libs::LibKernel::Memory;
namespace Help   = ImageHeapReadsHelpers;

constexpr const char* g_name       = "kyty_shim_image_heap_depth_and_bc_reads";
constexpr uint32_t    TexWidth     = 16u;
constexpr uint32_t    TexHeight    = 4u;
constexpr uint32_t    Lanes        = 64u;
constexpr uint32_t    ElementMask  = (1u << IR::ImageHeapKindShift) - 1u;
constexpr uint32_t    SwizzleRgba  = 0xfacu;
constexpr uint32_t    SwizzleDepth = 0x204u;

int g_failures        = 0;
int g_section_printed = 0;

void BeginSection() {
	g_section_printed = 0;
}

void Check(bool condition, const std::string& what) {
	if (condition) return;
	if (g_section_printed < 4) {
		std::fprintf(stderr, "%s: FAILED %s\n", g_name, what.c_str());
		++g_section_printed;
	}
	++g_failures;
}

int Finish() {
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %d failure(s)\n", g_name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", g_name);
	return 0;
}

float SrgbToLinear(uint8_t value) {
	const float c = static_cast<float>(value) / 255.0f;
	return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

float HalfToFloat(uint16_t bits) {
	const uint32_t sign = (uint32_t {bits} & 0x8000u) << 16u;
	const uint32_t exp  = (bits >> 10u) & 0x1fu;
	const uint32_t mant = bits & 0x3ffu;
	uint32_t       out  = 0u;
	if (exp == 0u) {
		if (mant == 0u) {
			out = sign;
		} else {
			uint32_t m = mant;
			int32_t  e = -14;
			while ((m & 0x400u) == 0u) {
				m <<= 1u;
				--e;
			}
			m &= 0x3ffu;
			out = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
		}
	} else if (exp == 31u) {
		out = sign | 0x7f800000u | (mant << 13u);
	} else {
		out = sign | ((exp + 112u) << 23u) | (mant << 13u);
	}
	return std::bit_cast<float>(out);
}

void WriteBits(uint64_t& lo, uint64_t& hi, uint32_t pos, uint32_t count, uint32_t value) {
	for (uint32_t i = 0; i < count; ++i) {
		const uint64_t bit = (uint64_t {value} >> i) & 1ull;
		const uint32_t at  = pos + i;
		if (at < 64u) {
			lo |= bit << at;
		} else {
			hi |= bit << (at - 64u);
		}
	}
}

std::array<uint8_t, 16> MakeBc6hMode11Block(const std::array<int32_t, 3>& ep0, const std::array<int32_t, 3>& ep1,
                                            const std::array<uint8_t, 16>& indices) {
	uint64_t lo = 0, hi = 0;
	WriteBits(lo, hi, 0u, 5u, 0x03u);
	WriteBits(lo, hi, 5u, 10u, static_cast<uint32_t>(ep0[0]) & 0x3ffu);
	WriteBits(lo, hi, 15u, 10u, static_cast<uint32_t>(ep0[1]) & 0x3ffu);
	WriteBits(lo, hi, 25u, 10u, static_cast<uint32_t>(ep0[2]) & 0x3ffu);
	WriteBits(lo, hi, 35u, 10u, static_cast<uint32_t>(ep1[0]) & 0x3ffu);
	WriteBits(lo, hi, 45u, 10u, static_cast<uint32_t>(ep1[1]) & 0x3ffu);
	WriteBits(lo, hi, 55u, 10u, static_cast<uint32_t>(ep1[2]) & 0x3ffu);
	WriteBits(lo, hi, 65u, 3u, indices[0] & 0x7u);
	for (uint32_t i = 1u; i < 16u; ++i) {
		WriteBits(lo, hi, 68u + (i - 1u) * 4u, 4u, indices[i] & 0xfu);
	}
	std::array<uint8_t, 16> block {};
	std::memcpy(block.data(), &lo, 8u);
	std::memcpy(block.data() + 8u, &hi, 8u);
	return block;
}

float Bc6hEndpointFloat(int32_t q, bool is_signed) {
	if (!is_signed) {
		const uint32_t u = q == 0 ? 0u : q == 1023 ? 0xffffu : ((static_cast<uint32_t>(q) << 6u) + 32u);
		const uint16_t h = static_cast<uint16_t>((u * 31u) >> 6u);
		return HalfToFloat(h);
	}
	const bool     neg = q < 0;
	const uint32_t mag = static_cast<uint32_t>(neg ? -q : q);
	const uint32_t u   = q == 0 ? 0u : mag >= 511u ? 0x7fffu : ((mag << 6u) + 32u);
	const uint16_t hm  = static_cast<uint16_t>((u * 31u) >> 5u);
	const uint16_t h   = neg ? static_cast<uint16_t>(0x8000u | hm) : hm;
	return HalfToFloat(h);
}

std::array<uint8_t, 16> MakeBc7Mode6Block(const std::array<uint8_t, 4>& ep0, const std::array<uint8_t, 4>& ep1,
                                          const std::array<uint8_t, 16>& indices) {
	uint64_t lo = 0, hi = 0;
	WriteBits(lo, hi, 0u, 7u, 0x40u);
	WriteBits(lo, hi, 7u, 7u, ep0[0] >> 1u);
	WriteBits(lo, hi, 14u, 7u, ep1[0] >> 1u);
	WriteBits(lo, hi, 21u, 7u, ep0[1] >> 1u);
	WriteBits(lo, hi, 28u, 7u, ep1[1] >> 1u);
	WriteBits(lo, hi, 35u, 7u, ep0[2] >> 1u);
	WriteBits(lo, hi, 42u, 7u, ep1[2] >> 1u);
	WriteBits(lo, hi, 49u, 7u, ep0[3] >> 1u);
	WriteBits(lo, hi, 56u, 7u, ep1[3] >> 1u);
	WriteBits(lo, hi, 63u, 1u, ep0[0] & 1u);
	WriteBits(lo, hi, 64u, 1u, ep1[0] & 1u);
	WriteBits(lo, hi, 65u, 3u, indices[0] & 0x7u);
	for (uint32_t i = 1u; i < 16u; ++i) {
		WriteBits(lo, hi, 68u + (i - 1u) * 4u, 4u, indices[i] & 0xfu);
	}
	std::array<uint8_t, 16> block {};
	std::memcpy(block.data(), &lo, 8u);
	std::memcpy(block.data() + 8u, &hi, 8u);
	return block;
}

IR::DescriptorValue MakeTextureDesc(uint64_t address, Prospero::BufferFormat format, uint32_t width = TexWidth,
                                    uint32_t height = TexHeight, Prospero::TileMode tile = Prospero::TileMode::kLinear,
                                    uint32_t swizzle = SwizzleRgba, uint32_t max_mip = 0u) {
	IR::DescriptorValue value {.dword_count = 8u};
	const uint32_t      w = width - 1u;
	const uint32_t      h = height - 1u;
	value.dwords[0]       = static_cast<uint32_t>(address >> 8u);
	value.dwords[1]       = static_cast<uint32_t>((address >> 40u) & 0xffu) |
	                        (static_cast<uint32_t>(format) << 20u) | ((w & 3u) << 30u);
	value.dwords[2]       = ((w >> 2u) & 0xfffu) | (h << 14u);
	value.dwords[3]       = swizzle | (max_mip << 16u) | (static_cast<uint32_t>(tile) << 20u) | (9u << 28u);
	value.dwords[4]       = 0u;
	value.dwords[5]       = max_mip << 4u;
	return value;
}

std::optional<std::vector<uint32_t>> Assemble(const std::string& text, std::string& messages) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	std::vector<uint32_t> spirv;
	if (!tools.Assemble(text, &spirv) || !tools.Validate(spirv)) return std::nullopt;
	return spirv;
}

bool ValidateSpirv(std::span<const uint32_t> spirv, std::string& messages) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	return tools.Validate(spirv.data(), spirv.size());
}

enum class ProbeMode { FetchRgba, SampleRgba, SampleDref };

std::string ProbeShaderText(ProbeMode mode) {
	const bool        is_dref = mode == ProbeMode::SampleDref;
	std::string       text    = R"(
OpCapability Shader
OpCapability ShaderNonUniform
OpCapability SampledImageArrayNonUniformIndexing
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %images %out %samp %push
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %images DescriptorSet 1
OpDecorate %images Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
OpDecorate %samp DescriptorSet 0
OpDecorate %samp Binding 1
OpDecorate %runtime ArrayStride 4
OpMemberDecorate %Words 0 Offset 0
OpDecorate %Words Block
OpMemberDecorate %Push 0 Offset 0
OpMemberDecorate %Push 1 Offset 4
OpMemberDecorate %Push 2 Offset 8
OpMemberDecorate %Push 3 Offset 12
OpDecorate %Push Block
OpDecorate %image_ptr NonUniform
OpDecorate %image NonUniform
%void = OpTypeVoid
%fn = OpTypeFunction %void
%u32 = OpTypeInt 32 0
%i32 = OpTypeInt 32 1
%f32 = OpTypeFloat 32
%v3u = OpTypeVector %u32 3
%v2i = OpTypeVector %i32 2
%v2f = OpTypeVector %f32 2
%v4f = OpTypeVector %f32 4
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c2 = OpConstant %u32 2
%c3 = OpConstant %u32 3
%c4 = OpConstant %u32 4
%c15 = OpConstant %u32 15
%cmask = OpConstant %u32 65535
%i0 = OpConstant %i32 0
%f0 = OpConstant %f32 0.0
%fhalf = OpConstant %f32 0.5
%finv16 = OpConstant %f32 0.0625
%ptr_in = OpTypePointer Input %v3u
%ptr_in_u32 = OpTypePointer Input %u32
%gid = OpVariable %ptr_in Input
)";
	text += is_dref ? "%img = OpTypeImage %f32 2D 1 0 0 1 Unknown\n"
	                : "%img = OpTypeImage %f32 2D 0 0 0 1 Unknown\n";
	text += R"(
%cheap = OpConstant %u32 65536
%img_array = OpTypeArray %img %cheap
%ptr_images = OpTypePointer UniformConstant %img_array
%ptr_img = OpTypePointer UniformConstant %img
%images = OpVariable %ptr_images UniformConstant
%tsamp = OpTypeSampler
%ptr_samp = OpTypePointer UniformConstant %tsamp
%samp = OpVariable %ptr_samp UniformConstant
%tsampled = OpTypeSampledImage %img
%runtime = OpTypeRuntimeArray %u32
%Words = OpTypeStruct %runtime
%ptr_words = OpTypePointer StorageBuffer %Words
%ptr_word = OpTypePointer StorageBuffer %u32
%out = OpVariable %ptr_words StorageBuffer
%Push = OpTypeStruct %u32 %u32 %u32 %u32
%ptr_push = OpTypePointer PushConstant %Push
%ptr_push_u32 = OpTypePointer PushConstant %u32
%push = OpVariable %ptr_push PushConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%gid_x_ptr = OpAccessChain %ptr_in_u32 %gid %c0
%gid_x = OpLoad %u32 %gid_x_ptr
%p0 = OpAccessChain %ptr_push_u32 %push %c0
%slot_raw = OpLoad %u32 %p0
%p1 = OpAccessChain %ptr_push_u32 %push %c1
%param1 = OpLoad %u32 %p1
%p2 = OpAccessChain %ptr_push_u32 %push %c2
%param2 = OpLoad %u32 %p2
%p3 = OpAccessChain %ptr_push_u32 %push %c3
%param3 = OpLoad %u32 %p3
%element = OpBitwiseAnd %u32 %slot_raw %cmask
%image_ptr = OpAccessChain %ptr_img %images %element
%image = OpLoad %img %image_ptr
%base = OpIMul %u32 %gid_x %c4
%base1 = OpIAdd %u32 %base %c1
%base2 = OpIAdd %u32 %base %c2
%base3 = OpIAdd %u32 %base %c3
%o0 = OpAccessChain %ptr_word %out %c0 %base
%o1 = OpAccessChain %ptr_word %out %c0 %base1
%o2 = OpAccessChain %ptr_word %out %c0 %base2
%o3 = OpAccessChain %ptr_word %out %c0 %base3
)";
	if (mode == ProbeMode::FetchRgba) {
		text += R"(
%x = OpBitwiseAnd %u32 %gid_x %param2
%x_i = OpBitcast %i32 %x
%lod_i = OpBitcast %i32 %param1
%coord = OpCompositeConstruct %v2i %x_i %i0
%texel = OpImageFetch %v4f %image %coord Lod %lod_i
%r = OpCompositeExtract %f32 %texel 0
%g = OpCompositeExtract %f32 %texel 1
%b = OpCompositeExtract %f32 %texel 2
%a = OpCompositeExtract %f32 %texel 3
%rb = OpBitcast %u32 %r
%gb = OpBitcast %u32 %g
%bb = OpBitcast %u32 %b
%ab = OpBitcast %u32 %a
OpStore %o0 %rb
OpStore %o1 %gb
OpStore %o2 %bb
OpStore %o3 %ab
)";
	} else if (mode == ProbeMode::SampleRgba) {
		text += R"(
%sampler = OpLoad %tsamp %samp
%sampled = OpSampledImage %tsampled %image %sampler
%x = OpBitwiseAnd %u32 %gid_x %c15
%xf = OpConvertUToF %f32 %x
%u_bias = OpBitcast %f32 %param2
%u_step = OpBitcast %f32 %param3
%u_sum = OpFAdd %f32 %xf %u_bias
%u = OpFMul %f32 %u_sum %u_step
%uv = OpCompositeConstruct %v2f %u %fhalf
%lod = OpBitcast %f32 %param1
%texel = OpImageSampleExplicitLod %v4f %sampled %uv Lod %lod
%r = OpCompositeExtract %f32 %texel 0
%g = OpCompositeExtract %f32 %texel 1
%b = OpCompositeExtract %f32 %texel 2
%a = OpCompositeExtract %f32 %texel 3
%rb = OpBitcast %u32 %r
%gb = OpBitcast %u32 %g
%bb = OpBitcast %u32 %b
%ab = OpBitcast %u32 %a
OpStore %o0 %rb
OpStore %o1 %gb
OpStore %o2 %bb
OpStore %o3 %ab
)";
	} else {
		text += R"(
%sampler = OpLoad %tsamp %samp
%sampled = OpSampledImage %tsampled %image %sampler
%x = OpBitwiseAnd %u32 %gid_x %c15
%xf = OpConvertUToF %f32 %x
%u_bias = OpBitcast %f32 %param2
%u_step = OpBitcast %f32 %param3
%u_sum = OpFAdd %f32 %xf %u_bias
%u = OpFMul %f32 %u_sum %u_step
%uv = OpCompositeConstruct %v2f %u %fhalf
%dref = OpBitcast %f32 %param1
%cmp = OpImageSampleDrefExplicitLod %f32 %sampled %uv %dref Lod %f0
%rb = OpBitcast %u32 %cmp
OpStore %o0 %rb
OpStore %o1 %c0
OpStore %o2 %c0
OpStore %o3 %c0
)";
	}
	text += R"(
OpReturn
OpFunctionEnd
)";
	return text;
}

struct ProbeKernel {
	vk::Device              device;
	vk::DescriptorSetLayout out_layout;
	vk::DescriptorPool      pool;
	vk::DescriptorSet       out_set;
	vk::PipelineLayout      layout;
	vk::Pipeline            fetch_rgba;
	vk::Pipeline            sample_rgba;
	vk::Pipeline            sample_dref;
	vk::Sampler             plain_nearest;
	vk::Sampler             cmp_less_nearest;
	vk::Sampler             cmp_greater_nearest;
	vk::Sampler             cmp_less_linear;
	std::unique_ptr<Buffer> out;
	std::unique_ptr<Buffer> host;

	~ProbeKernel() {
		if (!device) return;
		for (auto p: {fetch_rgba, sample_rgba, sample_dref}) {
			if (p) device.destroyPipeline(p);
		}
		for (auto s: {plain_nearest, cmp_less_nearest, cmp_greater_nearest, cmp_less_linear}) {
			if (s) device.destroySampler(s);
		}
		if (layout) device.destroyPipelineLayout(layout);
		if (pool) device.destroyDescriptorPool(pool);
		if (out_layout) device.destroyDescriptorSetLayout(out_layout);
	}
};

vk::Pipeline BuildProbePipeline(vk::Device device, vk::PipelineLayout layout, ProbeMode mode) {
	std::string messages;
	const auto  spirv = Assemble(ProbeShaderText(mode), messages);
	if (!spirv) {
		Check(false, "probe shader assembles and validates: " + messages);
		return nullptr;
	}
	const auto module = device.createShaderModule({.codeSize = spirv->size() * sizeof(uint32_t), .pCode = spirv->data()});
	if (module.result != vk::Result::eSuccess) return nullptr;
	const vk::ComputePipelineCreateInfo info {
	    .stage  = {.stage = vk::ShaderStageFlagBits::eCompute, .module = module.value, .pName = "main"},
	    .layout = layout};
	auto pipeline = device.createComputePipelines(nullptr, info);
	device.destroyShaderModule(module.value);
	return pipeline.result == vk::Result::eSuccess ? pipeline.value.front() : nullptr;
}

bool InitProbeKernel(GraphicContext& graphics, CommandScheduler& scheduler, ProbeKernel& kernel) {
	kernel.device = graphics.device;
	const std::array<vk::DescriptorSetLayoutBinding, 2> bindings {
	    vk::DescriptorSetLayoutBinding {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
	    vk::DescriptorSetLayoutBinding {1, vk::DescriptorType::eSampler, 1, vk::ShaderStageFlagBits::eCompute}};
	kernel.out_layout = graphics.device.createDescriptorSetLayout(
	    {.bindingCount = static_cast<uint32_t>(bindings.size()), .pBindings = bindings.data()}).value;
	const std::array set_layouts {kernel.out_layout, graphics.image_heap_layout};
	const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0, 4u * sizeof(uint32_t)};
	kernel.layout = graphics.device.createPipelineLayout(
	    {.setLayoutCount = static_cast<uint32_t>(set_layouts.size()),
	     .pSetLayouts = set_layouts.data(),
	     .pushConstantRangeCount = 1,
	     .pPushConstantRanges = &push}).value;
	const std::array<vk::DescriptorPoolSize, 2> sizes {
	    vk::DescriptorPoolSize {vk::DescriptorType::eStorageBuffer, 1},
	    vk::DescriptorPoolSize {vk::DescriptorType::eSampler, 1}};
	kernel.pool = graphics.device.createDescriptorPool(
	    {.maxSets = 1, .poolSizeCount = static_cast<uint32_t>(sizes.size()), .pPoolSizes = sizes.data()}).value;
	kernel.out_set = graphics.device.allocateDescriptorSets(
	    {.descriptorPool = kernel.pool, .descriptorSetCount = 1, .pSetLayouts = &kernel.out_layout}).value.front();
	const uint64_t bytes = uint64_t {Lanes} * 4u * sizeof(uint32_t);
	kernel.out = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
	                                      vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc,
	                                      bytes);
	kernel.host = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0,
	                                       vk::BufferUsageFlagBits::eTransferDst, bytes);
	auto make_sampler = [&](vk::Filter filter, bool compare, vk::CompareOp op) {
		vk::SamplerCreateInfo info {};
		info.magFilter    = filter;
		info.minFilter    = filter;
		info.mipmapMode   = vk::SamplerMipmapMode::eNearest;
		info.addressModeU = vk::SamplerAddressMode::eClampToEdge;
		info.addressModeV = vk::SamplerAddressMode::eClampToEdge;
		info.addressModeW = vk::SamplerAddressMode::eClampToEdge;
		info.compareEnable = compare ? VK_TRUE : VK_FALSE;
		info.compareOp    = op;
		info.minLod       = 0.0f;
		info.maxLod       = 16.0f;
		return graphics.device.createSampler(info).value;
	};
	kernel.plain_nearest       = make_sampler(vk::Filter::eNearest, false, vk::CompareOp::eNever);
	kernel.cmp_less_nearest    = make_sampler(vk::Filter::eNearest, true, vk::CompareOp::eLess);
	kernel.cmp_greater_nearest = make_sampler(vk::Filter::eNearest, true, vk::CompareOp::eGreater);
	kernel.cmp_less_linear     = make_sampler(vk::Filter::eLinear, true, vk::CompareOp::eLess);
	const vk::DescriptorBufferInfo out_info {kernel.out->Handle(), 0, bytes};
	const vk::DescriptorImageInfo  samp_info {kernel.plain_nearest, nullptr, vk::ImageLayout::eUndefined};
	const std::array<vk::WriteDescriptorSet, 2> writes {
	    vk::WriteDescriptorSet {.dstSet = kernel.out_set, .dstBinding = 0, .descriptorCount = 1,
	                            .descriptorType = vk::DescriptorType::eStorageBuffer, .pBufferInfo = &out_info},
	    vk::WriteDescriptorSet {.dstSet = kernel.out_set, .dstBinding = 1, .descriptorCount = 1,
	                            .descriptorType = vk::DescriptorType::eSampler, .pImageInfo = &samp_info}};
	graphics.device.updateDescriptorSets(writes, {});
	kernel.fetch_rgba  = BuildProbePipeline(graphics.device, kernel.layout, ProbeMode::FetchRgba);
	kernel.sample_rgba = BuildProbePipeline(graphics.device, kernel.layout, ProbeMode::SampleRgba);
	kernel.sample_dref = BuildProbePipeline(graphics.device, kernel.layout, ProbeMode::SampleDref);
	return kernel.fetch_rgba && kernel.sample_rgba && kernel.sample_dref;
}

void Wait(CommandScheduler& scheduler) {
	const auto tick = scheduler.CurrentTick();
	scheduler.Finish();
	scheduler.Wait(tick);
}

std::vector<std::array<float, 4>> RunProbe(ImageHeap& heap, CommandScheduler& scheduler, ProbeKernel& kernel,
                                           vk::Pipeline pipeline, vk::Sampler sampler, uint32_t slot, uint32_t p1,
                                           uint32_t p2, uint32_t p3) {
	const vk::DescriptorImageInfo samp_info {sampler, nullptr, vk::ImageLayout::eUndefined};
	const vk::WriteDescriptorSet  write {.dstSet = kernel.out_set, .dstBinding = 1, .descriptorCount = 1,
	                                     .descriptorType = vk::DescriptorType::eSampler, .pImageInfo = &samp_info};
	kernel.device.updateDescriptorSets(write, {});
	auto& command = scheduler.Current();
	command.EndRendering();
	heap.Commit(command, vk::PipelineBindPoint::eCompute, kernel.layout);
	const std::array<uint32_t, 4> push {slot, p1, p2, p3};
	const auto                    layout = kernel.layout;
	const auto                    set    = kernel.out_set;
	const auto                    out    = kernel.out->Handle();
	const auto                    host   = kernel.host->Handle();
	const uint64_t                bytes  = uint64_t {Lanes} * 4u * sizeof(uint32_t);
	command.Handle().Custom([=](vk::CommandBuffer native) {
		native.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
		native.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout, 0, set, {});
		native.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), push.data());
		native.dispatch(1u, 1u, 1u);
		const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
		                                 .dstAccessMask = vk::AccessFlagBits::eTransferRead};
		native.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer, {},
		                       barrier, {}, {});
		native.copyBuffer(out, host, vk::BufferCopy {0, 0, bytes});
	});
	Wait(scheduler);
	kernel.host->Invalidate(0, bytes);
	std::vector<std::array<float, 4>> values(Lanes);
	std::memcpy(values.data(), kernel.host->Mapped().data(), bytes);
	return values;
}

std::vector<uint32_t> ReadSlots(CommandScheduler& scheduler, GraphicContext& graphics, const ImageHeap& heap,
                                uint64_t slots, uint32_t count) {
	const auto* source = Help::SlotBuffer(heap, slots);
	if (source == nullptr) return {};
	const uint64_t bytes = uint64_t {count} * sizeof(uint32_t);
	Buffer         host(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, bytes);
	auto&          command = scheduler.Current();
	command.EndRendering();
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eTransferRead};
	command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {},
	                                 1, &barrier, 0, nullptr, 0, nullptr);
	host.CopyFrom(command, *source, 0, 0, bytes);
	Wait(scheduler);
	host.Invalidate(0, bytes);
	std::vector<uint32_t> words(count);
	std::memcpy(words.data(), host.Mapped().data(), bytes);
	return words;
}

uint32_t AcquireSingleHeapSlot(ImageHeap& heap, RenderExecutor& executor, CommandScheduler& scheduler,
                               GraphicContext& graphics, BufferCache& buffers, uint64_t table_addr,
                               const IR::DescriptorValue& desc, bool depth_compare, bool skip_degamma,
                               bool use_table_profile) {
	Memory::WriteBacking(table_addr, desc.dwords.data(), sizeof(desc.dwords));
	buffers.InvalidateMemory(table_addr, sizeof(desc.dwords));
	IR::ImageResource root;
	root.resource_class = IR::ImageResourceClass::Sampled;
	root.read           = true;
	root.dimension      = RC::Decoder::ImageDimension::Dim2D;
	root.depth_compare  = depth_compare;
	root.skip_degamma   = skip_degamma;
	IR::ImageResource       profile = use_table_profile ? IR::ImageTableHeapProfile(root, skip_degamma) : root;
	const auto              kinds   = IR::GenericHeapKinds(root);
	IR::ImageHeapRequest    request {.base  = table_addr,
	                                 .size  = 32u,
	                                 .step  = 32u,
	                                 .count = 1u,
	                                 .root  = &profile,
	                                 .table = use_table_profile};
	if (!use_table_profile) request.fixed_kinds = kinds;
	IR::ImageHeapView view;
	heap.BeginDraw();
	if (!heap.Acquire(request, view)) return 0u;
	heap.Rebind(executor);
	Help::Fill(heap, scheduler.Current());
	const auto words = ReadSlots(scheduler, graphics, heap, view.slots, 8u);
	if (words.empty() || words[0] == 0u) return 0u;
	return words[0] & ElementMask;
}

ImageId CreateDepthTargetWithValues(RenderContext& renderer, GraphicContext& graphics, CommandScheduler& scheduler,
                                    uint64_t address, vk::Format format, Prospero::BufferFormat guest_format,
                                    uint32_t bpp, std::span<const std::byte> depth_bytes, bool has_stencil = false) {
	TextureCache::ImageDesc desc {};
	desc.type                 = TextureCache::BindingType::DepthTarget;
	desc.info.data            = {address, 0};
	desc.info.pixel_format    = format;
	desc.info.guest_format    = guest_format;
	desc.info.type            = Prospero::ImageType::kColor2D;
	desc.info.extent          = vk::Extent3D {TexWidth, TexHeight, 1u};
	desc.info.resources       = {1u, 1u};
	desc.info.bytes_per_block = bpp;
	desc.info.samples         = 1u;
	desc.info.tile_mode       = Prospero::TileMode::kDepth;
	if (has_stencil) desc.info.stencil = {address + 0x20000u, 0x10000u};
	desc.info.UpdateSize();
	desc.view_info.format      = format;
	desc.view_info.type        = vk::ImageViewType::e2D;
	desc.view_info.aspect      = vk::ImageAspectFlagBits::eDepth;
	desc.view_info.level_count = 1u;
	desc.view_info.layer_count = 1u;
	desc.view_info.usage       = vk::ImageUsageFlagBits::eDepthStencilAttachment;
	auto&      textures        = renderer.GetTextureCache();
	const auto id              = textures.FindImage(desc);
	(void)textures.FindDepthTarget(id, desc, nullptr, {1.0f, 0});
	auto&  image = textures.GetImage(id);
	Buffer stage(graphics, scheduler, MemoryUsage::Upload, 0, vk::BufferUsageFlagBits::eTransferSrc, depth_bytes.size());
	std::memcpy(stage.Mapped().data(), depth_bytes.data(), depth_bytes.size());
	stage.Flush(0, depth_bytes.size());
	std::unique_ptr<Buffer> stencil_stage;
	if (has_stencil) {
		const size_t sbytes = TexWidth * TexHeight;
		stencil_stage       = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
		                                               vk::BufferUsageFlagBits::eTransferSrc, sbytes);
		std::memset(stencil_stage->Mapped().data(), 0xa5, sbytes);
		stencil_stage->Flush(0, sbytes);
	}
	auto& command = scheduler.Current();
	command.EndRendering();
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, std::nullopt, command.Handle());
	const auto dst_img  = image.backing.image;
	const auto src_buf  = stage.Handle();
	const auto sten_buf = stencil_stage != nullptr ? stencil_stage->Handle() : vk::Buffer {};
	command.Handle().Custom([=](vk::CommandBuffer native) {
		const vk::BufferImageCopy region {.bufferOffset      = 0,
		                                  .bufferRowLength   = TexWidth,
		                                  .bufferImageHeight = TexHeight,
		                                  .imageSubresource  = {vk::ImageAspectFlagBits::eDepth, 0, 0, 1},
		                                  .imageExtent       = {TexWidth, TexHeight, 1}};
		native.copyBufferToImage(src_buf, dst_img, vk::ImageLayout::eTransferDstOptimal, region);
		if (has_stencil) {
			const vk::BufferImageCopy sregion {.bufferOffset      = 0,
			                                   .bufferRowLength   = TexWidth,
			                                   .bufferImageHeight = TexHeight,
			                                   .imageSubresource  = {vk::ImageAspectFlagBits::eStencil, 0, 0, 1},
			                                   .imageExtent       = {TexWidth, TexHeight, 1}};
			native.copyBufferToImage(sten_buf, dst_img, vk::ImageLayout::eTransferDstOptimal, sregion);
		}
	});
	image.RefreshComplete();
	image.MarkGpuModified();
	image.Transit(vk::ImageLayout::eDepthStencilAttachmentOptimal, vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
	              std::nullopt, command.Handle());
	Wait(scheduler);
	return id;
}

bool HasDepthAspectView(const Image& image, vk::Format expected_format) {
	for (const auto& cached: image.views) {
		if (cached.info.aspect == vk::ImageAspectFlagBits::eDepth && cached.info.format == expected_format &&
		    static_cast<bool>(cached.view)) {
			return true;
		}
	}
	return false;
}

float ExpectedD16(uint32_t x) {
	const uint16_t raw = (x & 1u) != 0u ? static_cast<uint16_t>(39321u + (x / 2u) * 2600u)
	                                    : static_cast<uint16_t>(6554u + (x / 2u) * 2600u);
	return static_cast<float>(raw) / 65535.0f;
}

uint16_t RawD16(uint32_t x) {
	return (x & 1u) != 0u ? static_cast<uint16_t>(39321u + (x / 2u) * 2600u)
	                      : static_cast<uint16_t>(6554u + (x / 2u) * 2600u);
}

float ExpectedD32(uint32_t x) {
	return (x & 1u) != 0u ? 0.625f + static_cast<float>(x / 2u) * 0.03125f
	                      : 0.125f + static_cast<float>(x / 2u) * 0.03125f;
}

bool Near(float actual, float expected, float tol) {
	return std::isfinite(actual) && std::fabs(actual - expected) <= tol;
}

void CheckDepthAndBcHeapDirect(GraphicContext& graphics, uint64_t base, uint64_t bytes) {
	RenderContext renderer(graphics);
	if (!renderer.MapMemory(base, bytes)) {
		Check(false, "direct: map guest memory into GPU mirror");
		return;
	}
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap     = renderer.GetImageHeap();
	auto& buffers  = renderer.GetBufferCache();
	auto& textures = renderer.GetTextureCache();
	auto& executor = renderer.GetRenderExecutor();
	RenderExecutorTestAccess::Reset(executor);

	ProbeKernel kernel;
	if (!InitProbeKernel(graphics, scheduler, kernel)) {
		Check(false, "direct: build probe pipelines");
		return;
	}

	uint64_t next_region = base + 0x40000u;
	auto     alloc       = [&](uint64_t size = 0x40000u) {
        const uint64_t addr = next_region;
        next_region += size;
        Check(next_region <= base + bytes, "direct: guest sub-region fits mapping");
        return addr;
	};
	const uint64_t table_addr = base + 0x10000u;

	std::array<uint16_t, TexWidth * TexHeight> d16_data {};
	std::array<float, TexWidth * TexHeight>    d32_data {};
	for (uint32_t y = 0; y < TexHeight; ++y) {
		for (uint32_t x = 0; x < TexWidth; ++x) {
			d16_data[y * TexWidth + x] = RawD16(x);
			d32_data[y * TexWidth + x] = ExpectedD32(x);
		}
	}

	const uint32_t half_bits  = std::bit_cast<uint32_t>(0.5f);
	const uint32_t inv16_bits = std::bit_cast<uint32_t>(1.0f / static_cast<float>(TexWidth));
	const uint32_t zero_bits  = std::bit_cast<uint32_t>(0.0f);
	const uint32_t one_bits   = std::bit_cast<uint32_t>(1.0f);

	struct DepthTargetCase {
		const char*            label;
		vk::Format             vk_format;
		Prospero::BufferFormat guest_format;
		uint32_t               bpp;
		bool                   has_stencil;
		bool                   is_d16;
	};
	const std::array<DepthTargetCase, 3> depth_targets {{
	    {"D16Unorm target", vk::Format::eD16Unorm, Prospero::BufferFormat::k16UNorm, 2u, false, true},
	    {"D32Sfloat target", vk::Format::eD32Sfloat, Prospero::BufferFormat::k32Float, 4u, false, false},
	    {"D32SfloatS8Uint target", vk::Format::eD32SfloatS8Uint, Prospero::BufferFormat::k32Float, 4u, true, false},
	}};

	for (const auto& tc: depth_targets) {
		BeginSection();
		const uint64_t addr      = alloc(0x80000u);
		const auto     data_span = tc.is_d16 ? std::span<const std::byte>(std::as_bytes(std::span(d16_data)))
		                                     : std::span<const std::byte>(std::as_bytes(std::span(d32_data)));
		const auto     target_id =
		    CreateDepthTargetWithValues(renderer, graphics, scheduler, addr, tc.vk_format, tc.guest_format, tc.bpp,
		                                data_span, tc.has_stencil);
		const auto desc = MakeTextureDesc(addr, tc.guest_format, TexWidth, TexHeight, Prospero::TileMode::kDepth,
		                                  SwizzleDepth);

		const uint32_t plain_slot =
		    AcquireSingleHeapSlot(heap, executor, scheduler, graphics, buffers, table_addr, desc, false, false, false);
		Check(plain_slot != 0u, std::string(tc.label) + ": plain heap slot is non-null");
		const auto plain_img = plain_slot != 0u ? Help::ImageOf(heap, plain_slot) : ImageId {};
		Check(plain_img == target_id, std::string(tc.label) + ": plain heap slot resolves existing depth target");
		if (plain_img) {
			Check(HasDepthAspectView(textures.GetImage(plain_img), tc.vk_format),
			      std::string(tc.label) + ": plain view has VK_IMAGE_ASPECT_DEPTH_BIT");
		}
		if (plain_slot != 0u) {
			const auto fetched = RunProbe(heap, scheduler, kernel, kernel.fetch_rgba, kernel.plain_nearest, plain_slot,
			                              0u, TexWidth - 1u, 0u);
			const auto sampled = RunProbe(heap, scheduler, kernel, kernel.sample_rgba, kernel.plain_nearest, plain_slot,
			                              zero_bits, half_bits, inv16_bits);
			for (uint32_t lane = 0; lane < Lanes; ++lane) {
				const float expected = tc.is_d16 ? ExpectedD16(lane % TexWidth) : ExpectedD32(lane % TexWidth);
				Check(Near(fetched[lane][0], expected, 1e-4f),
				      std::string(tc.label) + " plain fetch lane " + std::to_string(lane) + " got " +
				          std::to_string(fetched[lane][0]) + " expected " + std::to_string(expected));
				Check(Near(sampled[lane][0], expected, 1e-4f),
				      std::string(tc.label) + " plain sample lane " + std::to_string(lane) + " got " +
				          std::to_string(sampled[lane][0]) + " expected " + std::to_string(expected));
			}
		}

		const uint32_t cmp_slot =
		    AcquireSingleHeapSlot(heap, executor, scheduler, graphics, buffers, table_addr + 0x100u, desc, true, false,
		                          false);
		Check(cmp_slot != 0u, std::string(tc.label) + ": depth_compare heap slot is non-null");
		const auto cmp_img = cmp_slot != 0u ? Help::ImageOf(heap, cmp_slot) : ImageId {};
		Check(cmp_img == target_id, std::string(tc.label) + ": depth_compare resolves existing depth target");
		if (cmp_img) {
			Check(HasDepthAspectView(textures.GetImage(cmp_img), tc.vk_format),
			      std::string(tc.label) + ": depth_compare view has VK_IMAGE_ASPECT_DEPTH_BIT");
		}
		if (cmp_slot != 0u) {
			const auto less_out = RunProbe(heap, scheduler, kernel, kernel.sample_dref, kernel.cmp_less_nearest,
			                               cmp_slot, half_bits, half_bits, inv16_bits);
			const auto gt_out = RunProbe(heap, scheduler, kernel, kernel.sample_dref, kernel.cmp_greater_nearest,
			                             cmp_slot, half_bits, half_bits, inv16_bits);
			for (uint32_t lane = 0; lane < Lanes; ++lane) {
				const bool  odd = (lane & 1u) != 0u;
				Check(Near(less_out[lane][0], odd ? 1.0f : 0.0f, 1e-4f),
				      std::string(tc.label) + " compare LESS lane " + std::to_string(lane) + " got " +
				          std::to_string(less_out[lane][0]));
				Check(Near(gt_out[lane][0], odd ? 0.0f : 1.0f, 1e-4f),
				      std::string(tc.label) + " compare GREATER lane " + std::to_string(lane) + " got " +
				          std::to_string(gt_out[lane][0]));
			}
			const auto pcf_mid = RunProbe(heap, scheduler, kernel, kernel.sample_dref, kernel.cmp_less_linear, cmp_slot,
			                              half_bits, one_bits, inv16_bits);
			Check(Near(pcf_mid[0][0], 0.5f, 0.05f),
			      std::string(tc.label) + " compare linear PCF boundary expected ~0.5 got " +
			          std::to_string(pcf_mid[0][0]));
		}
		if (plain_slot != 0u && cmp_slot != 0u) {
			const auto plain_again = RunProbe(heap, scheduler, kernel, kernel.fetch_rgba, kernel.plain_nearest,
			                                  plain_slot, 0u, TexWidth - 1u, 0u);
			const auto cmp_again = RunProbe(heap, scheduler, kernel, kernel.sample_dref, kernel.cmp_less_nearest,
			                                cmp_slot, half_bits, half_bits, inv16_bits);
			const float expected0 = tc.is_d16 ? ExpectedD16(0u) : ExpectedD32(0u);
			const float expected1 = tc.is_d16 ? ExpectedD16(1u) : ExpectedD32(1u);
			Check(Near(plain_again[0][0], expected0, 1e-4f) && Near(plain_again[1][0], expected1, 1e-4f) &&
			          Near(cmp_again[0][0], 0.0f, 1e-4f) && Near(cmp_again[1][0], 1.0f, 1e-4f),
			      std::string(tc.label) + ": simultaneous plain and depth_compare heap slots coexist cleanly");
		}
		const uint32_t table_cmp_slot =
		    AcquireSingleHeapSlot(heap, executor, scheduler, graphics, buffers, table_addr + 0x180u, desc, true, false,
		                          true);
		Check(table_cmp_slot != 0u && Help::ImageOf(heap, table_cmp_slot) == target_id,
		      std::string(tc.label) + ": table-profile depth_compare resolves existing depth target");
		if (table_cmp_slot != 0u) {
			const auto table_less = RunProbe(heap, scheduler, kernel, kernel.sample_dref, kernel.cmp_less_nearest,
			                                 table_cmp_slot, half_bits, half_bits, inv16_bits);
			Check(Near(table_less[0][0], 0.0f, 1e-4f) && Near(table_less[1][0], 1.0f, 1e-4f),
			      std::string(tc.label) + ": table-profile depth_compare LESS matches");
		}
		std::printf("%s: verified %s (plain fetch/sample + compare LESS/GREATER/PCF)\n", g_name, tc.label);
	}

	struct PromotedDepthCase {
		const char*            label;
		Prospero::BufferFormat format;
		vk::Format             expected_depth_vk;
		bool                   prebind_color;
		bool                   is_d16;
	};
	const std::array<PromotedDepthCase, 4> promoted_cases {{
	    {"CPU k16UNorm -> D16Unorm compare", Prospero::BufferFormat::k16UNorm, vk::Format::eD16Unorm, false, true},
	    {"CPU k32Float -> D32Sfloat compare", Prospero::BufferFormat::k32Float, vk::Format::eD32Sfloat, false, false},
	    {"R16Unorm color -> D16Unorm compare", Prospero::BufferFormat::k16UNorm, vk::Format::eD16Unorm, true, true},
	    {"R32Sfloat color -> D32Sfloat compare", Prospero::BufferFormat::k32Float, vk::Format::eD32Sfloat, true, false},
	}};
	for (const auto& pc: promoted_cases) {
		BeginSection();
		const uint64_t addr = alloc(0x40000u);
		TileSizeAlign  lin_total {};
		TileSizeOffset lin_offsets[16] {};
		TilePaddedSize lin_padded[16] {};
		TileGetTextureSize(pc.format, TexWidth, TexHeight, 1u, Prospero::TileMode::kLinear, &lin_total, lin_offsets,
		                   lin_padded);
		std::vector<uint8_t> lin_payload(lin_total.size, 0u);
		const uint32_t       stride = lin_padded[0].width;
		for (uint32_t y = 0; y < TexHeight; ++y) {
			if (pc.is_d16) {
				std::memcpy(lin_payload.data() + lin_offsets[0].offset +
				                static_cast<size_t>(y) * stride * sizeof(uint16_t),
				            d16_data.data() + y * TexWidth, TexWidth * sizeof(uint16_t));
			} else {
				std::memcpy(lin_payload.data() + lin_offsets[0].offset +
				                static_cast<size_t>(y) * stride * sizeof(float),
				            d32_data.data() + y * TexWidth, TexWidth * sizeof(float));
			}
		}
		Memory::WriteBacking(addr, lin_payload.data(), lin_payload.size());
		buffers.InvalidateMemory(addr, lin_payload.size());
		const auto desc =
		    MakeTextureDesc(addr, pc.format, TexWidth, TexHeight, Prospero::TileMode::kLinear, SwizzleDepth);
		uint32_t color_slot = 0u;
		if (pc.prebind_color) {
			color_slot =
			    AcquireSingleHeapSlot(heap, executor, scheduler, graphics, buffers, table_addr + 0x200u, desc, false,
			                          false, false);
			Check(color_slot != 0u, std::string(pc.label) + ": pre-bound color slot is non-null");
			if (color_slot != 0u) {
				const auto cvals = RunProbe(heap, scheduler, kernel, kernel.fetch_rgba, kernel.plain_nearest,
				                            color_slot, 0u, TexWidth - 1u, 0u);
				const float e0   = pc.is_d16 ? ExpectedD16(0u) : ExpectedD32(0u);
				const float e1   = pc.is_d16 ? ExpectedD16(1u) : ExpectedD32(1u);
				Check(Near(cvals[0][0], e0, 1e-4f) && Near(cvals[1][0], e1, 1e-4f),
				      std::string(pc.label) + ": pre-bound color read matches");
			}
		}
		const uint32_t cmp_slot =
		    AcquireSingleHeapSlot(heap, executor, scheduler, graphics, buffers, table_addr + 0x300u, desc, true, false,
		                          false);
		Check(cmp_slot != 0u, std::string(pc.label) + ": depth_compare heap slot is non-null");
		if (cmp_slot != 0u) {
			const auto img = Help::ImageOf(heap, cmp_slot);
			Check(static_cast<bool>(img) && HasDepthAspectView(textures.GetImage(img), pc.expected_depth_vk),
			      std::string(pc.label) + ": promoted view uses depth aspect and format");
			const auto less_out = RunProbe(heap, scheduler, kernel, kernel.sample_dref, kernel.cmp_less_nearest,
			                               cmp_slot, half_bits, half_bits, inv16_bits);
			const auto gt_out = RunProbe(heap, scheduler, kernel, kernel.sample_dref, kernel.cmp_greater_nearest,
			                             cmp_slot, half_bits, half_bits, inv16_bits);
			for (uint32_t lane = 0; lane < Lanes; ++lane) {
				const bool odd = (lane & 1u) != 0u;
				Check(Near(less_out[lane][0], odd ? 1.0f : 0.0f, 1e-4f),
				      std::string(pc.label) + " LESS lane " + std::to_string(lane) + " got " +
				          std::to_string(less_out[lane][0]));
				Check(Near(gt_out[lane][0], odd ? 0.0f : 1.0f, 1e-4f),
				      std::string(pc.label) + " GREATER lane " + std::to_string(lane) + " got " +
				          std::to_string(gt_out[lane][0]));
			}
		}
		std::printf("%s: verified %s\n", g_name, pc.label);
	}

	if (graphics.physical_device.getFeatures().textureCompressionBC) {
		const std::array<uint8_t, 16> checker_indices {0, 15, 0, 15, 0, 15, 0, 15, 0, 15, 0, 15, 0, 15, 0, 15};

		for (const bool is_signed: {false, true}) {
			BeginSection();
			const auto format = is_signed ? Prospero::BufferFormat::kBc6SFloat : Prospero::BufferFormat::kBc6UFloat;
			std::array<uint8_t, 64>                 payload {};
			std::array<std::array<float, 4>, TexWidth> expected {};
			for (uint32_t b = 0; b < 4u; ++b) {
				const std::array<int32_t, 3> ep0 = is_signed
				                                       ? std::array<int32_t, 3> {-256 + static_cast<int32_t>(b) * 24,
				                                                                 192 + static_cast<int32_t>(b) * 16,
				                                                                 -160 - static_cast<int32_t>(b) * 12}
				                                       : std::array<int32_t, 3> {480 + static_cast<int32_t>(b) * 16,
				                                                                 512 + static_cast<int32_t>(b) * 12,
				                                                                 544 + static_cast<int32_t>(b) * 8};
				const std::array<int32_t, 3> ep1 = is_signed
				                                       ? std::array<int32_t, 3> {288 - static_cast<int32_t>(b) * 16,
				                                                                 -224 + static_cast<int32_t>(b) * 12,
				                                                                 240 - static_cast<int32_t>(b) * 16}
				                                       : std::array<int32_t, 3> {560 - static_cast<int32_t>(b) * 12,
				                                                                 448 + static_cast<int32_t>(b) * 20,
				                                                                 592 - static_cast<int32_t>(b) * 10};
				const auto block = MakeBc6hMode11Block(ep0, ep1, checker_indices);
				std::memcpy(payload.data() + b * 16u, block.data(), 16u);
				for (uint32_t lx = 0; lx < 4u; ++lx) {
					const auto& ep = (lx & 1u) == 0u ? ep0 : ep1;
					expected[b * 4u + lx] = {Bc6hEndpointFloat(ep[0], is_signed), Bc6hEndpointFloat(ep[1], is_signed),
					                         Bc6hEndpointFloat(ep[2], is_signed), 1.0f};
				}
			}
			const uint64_t addr = alloc(0x40000u);
			Memory::WriteBacking(addr, payload.data(), payload.size());
			buffers.InvalidateMemory(addr, payload.size());
			const auto     desc = MakeTextureDesc(addr, format, TexWidth, TexHeight);
			const uint32_t slot =
			    AcquireSingleHeapSlot(heap, executor, scheduler, graphics, buffers, table_addr + 0x400u, desc, false,
			                          false, false);
			Check(slot != 0u, std::string(is_signed ? "BC6H_SFLOAT" : "BC6H_UFLOAT") + ": non-null heap slot");
			if (slot != 0u) {
				const auto fetched =
				    RunProbe(heap, scheduler, kernel, kernel.fetch_rgba, kernel.plain_nearest, slot, 0u, TexWidth - 1u, 0u);
				const auto sampled = RunProbe(heap, scheduler, kernel, kernel.sample_rgba, kernel.plain_nearest, slot,
				                              zero_bits, half_bits, inv16_bits);
				for (uint32_t lane = 0; lane < Lanes; ++lane) {
					const auto& exp = expected[lane % TexWidth];
					for (uint32_t c = 0; c < 4u; ++c) {
						const float tol = std::max(0.02f, std::fabs(exp[c]) * 0.01f);
						Check(Near(fetched[lane][c], exp[c], tol),
						      std::string(is_signed ? "BC6H_SFLOAT" : "BC6H_UFLOAT") + " fetch lane=" +
						          std::to_string(lane) + " c=" + std::to_string(c) + " got=" +
						          std::to_string(fetched[lane][c]) + " exp=" + std::to_string(exp[c]));
						Check(Near(sampled[lane][c], exp[c], tol),
						      std::string(is_signed ? "BC6H_SFLOAT" : "BC6H_UFLOAT") + " sample lane=" +
						          std::to_string(lane) + " c=" + std::to_string(c) + " got=" +
						          std::to_string(sampled[lane][c]) + " exp=" + std::to_string(exp[c]));
					}
				}
			}
			std::printf("%s: verified %s (RGBA fetch + sample)\n", g_name,
			            is_signed ? "BC6H_SFLOAT" : "BC6H_UFLOAT");
		}

		TileSizeAlign  bc7_total {};
		TileSizeOffset bc7_offsets[16] {};
		TilePaddedSize bc7_padded[16] {};
		TileGetTextureSize(Prospero::BufferFormat::kBc7UNorm, TexWidth, TexHeight, 2u,
		                   Prospero::TileMode::kLinear, &bc7_total, bc7_offsets, bc7_padded);
		std::vector<uint8_t>                       bc7_payload(bc7_total.size, 0u);
		std::array<std::array<uint8_t, 4>, TexWidth> bc7_mip0_rgba {};
		std::array<std::array<uint8_t, 4>, 8>      bc7_mip1_rgba {};
		for (uint32_t b = 0; b < 4u; ++b) {
			const std::array<uint8_t, 4> ep0 {static_cast<uint8_t>(40u + b * 32u), static_cast<uint8_t>(220u - b * 28u),
			                                  static_cast<uint8_t>(80u + b * 24u), static_cast<uint8_t>(64u + b * 40u)};
			const std::array<uint8_t, 4> ep1 {static_cast<uint8_t>(200u - b * 20u), static_cast<uint8_t>(60u + b * 36u),
			                                  static_cast<uint8_t>(240u - b * 32u), static_cast<uint8_t>(244u - b * 20u)};
			const auto block = MakeBc7Mode6Block(ep0, ep1, checker_indices);
			std::memcpy(bc7_payload.data() + bc7_offsets[0].offset + b * 16u, block.data(), 16u);
			for (uint32_t lx = 0; lx < 4u; ++lx) bc7_mip0_rgba[b * 4u + lx] = (lx & 1u) == 0u ? ep0 : ep1;
		}
		for (uint32_t b = 0; b < 2u; ++b) {
			const std::array<uint8_t, 4> ep0 {static_cast<uint8_t>(16u + b * 100u), static_cast<uint8_t>(180u - b * 60u),
			                                  static_cast<uint8_t>(240u - b * 80u), static_cast<uint8_t>(200u - b * 50u)};
			const std::array<uint8_t, 4> ep1 {static_cast<uint8_t>(230u - b * 80u), static_cast<uint8_t>(30u + b * 90u),
			                                  static_cast<uint8_t>(50u + b * 70u), static_cast<uint8_t>(100u + b * 60u)};
			const auto block = MakeBc7Mode6Block(ep0, ep1, checker_indices);
			std::memcpy(bc7_payload.data() + bc7_offsets[1].offset + b * 16u, block.data(), 16u);
			for (uint32_t lx = 0; lx < 4u; ++lx) bc7_mip1_rgba[b * 4u + lx] = (lx & 1u) == 0u ? ep0 : ep1;
		}
		BeginSection();
		const uint64_t bc7_unorm_addr = alloc(0x40000u);
		Memory::WriteBacking(bc7_unorm_addr, bc7_payload.data(), bc7_payload.size());
		buffers.InvalidateMemory(bc7_unorm_addr, bc7_payload.size());
		const auto bc7_unorm_desc = MakeTextureDesc(bc7_unorm_addr, Prospero::BufferFormat::kBc7UNorm, TexWidth,
		                                            TexHeight, Prospero::TileMode::kLinear, SwizzleRgba, 1u);
		const uint32_t bc7_unorm_slot =
		    AcquireSingleHeapSlot(heap, executor, scheduler, graphics, buffers, table_addr + 0x500u, bc7_unorm_desc,
		                          false, false, false);
		Check(bc7_unorm_slot != 0u, "BC7_UNORM (2 mips): non-null heap slot");
		if (bc7_unorm_slot != 0u) {
			const auto mip0 = RunProbe(heap, scheduler, kernel, kernel.fetch_rgba, kernel.plain_nearest, bc7_unorm_slot,
			                           0u, TexWidth - 1u, 0u);
			const auto mip1 =
			    RunProbe(heap, scheduler, kernel, kernel.fetch_rgba, kernel.plain_nearest, bc7_unorm_slot, 1u, 7u, 0u);
			for (uint32_t lane = 0; lane < Lanes; ++lane) {
				for (uint32_t c = 0; c < 4u; ++c) {
					const float e0 = static_cast<float>(bc7_mip0_rgba[lane % TexWidth][c]) / 255.0f;
					const float e1 = static_cast<float>(bc7_mip1_rgba[lane % 8u][c]) / 255.0f;
					Check(Near(mip0[lane][c], e0, 0.005f),
					      "BC7_UNORM mip0 lane=" + std::to_string(lane) + " c=" + std::to_string(c) + " got=" +
					          std::to_string(mip0[lane][c]) + " exp=" + std::to_string(e0));
					Check(Near(mip1[lane][c], e1, 0.005f),
					      "BC7_UNORM mip1 lane=" + std::to_string(lane) + " c=" + std::to_string(c) + " got=" +
					          std::to_string(mip1[lane][c]) + " exp=" + std::to_string(e1));
				}
			}
		}

		BeginSection();
		const uint64_t bc7_srgb_addr = alloc(0x40000u);
		TileSizeAlign  bc7_srgb_total {};
		TileSizeOffset bc7_srgb_offsets[16] {};
		TilePaddedSize bc7_srgb_padded[16] {};
		TileGetTextureSize(Prospero::BufferFormat::kBc7Srgb, TexWidth, TexHeight, 1u, Prospero::TileMode::kLinear,
		                   &bc7_srgb_total, bc7_srgb_offsets, bc7_srgb_padded);
		std::vector<uint8_t> bc7_srgb_payload(bc7_srgb_total.size, 0u);
		std::memcpy(bc7_srgb_payload.data() + bc7_srgb_offsets[0].offset,
		            bc7_payload.data() + bc7_offsets[0].offset, 4u * 16u);
		Memory::WriteBacking(bc7_srgb_addr, bc7_srgb_payload.data(), bc7_srgb_payload.size());
		buffers.InvalidateMemory(bc7_srgb_addr, bc7_srgb_payload.size());
		const auto bc7_srgb_desc = MakeTextureDesc(bc7_srgb_addr, Prospero::BufferFormat::kBc7Srgb, TexWidth, TexHeight);
		const uint32_t bc7_srgb_slot =
		    AcquireSingleHeapSlot(heap, executor, scheduler, graphics, buffers, table_addr + 0x600u, bc7_srgb_desc,
		                          false, false, true);
		const uint32_t bc7_skip_slot =
		    AcquireSingleHeapSlot(heap, executor, scheduler, graphics, buffers, table_addr + 0x700u, bc7_srgb_desc,
		                          false, true, true);
		Check(bc7_srgb_slot != 0u && bc7_skip_slot != 0u && bc7_srgb_slot != bc7_skip_slot,
		      "BC7_SRGB: sRGB and skip_degamma resolve distinct non-null heap slots");
		if (bc7_srgb_slot != 0u && bc7_skip_slot != 0u) {
			const auto srgb_out = RunProbe(heap, scheduler, kernel, kernel.fetch_rgba, kernel.plain_nearest,
			                               bc7_srgb_slot, 0u, TexWidth - 1u, 0u);
			const auto raw_out = RunProbe(heap, scheduler, kernel, kernel.fetch_rgba, kernel.plain_nearest,
			                              bc7_skip_slot, 0u, TexWidth - 1u, 0u);
			for (uint32_t lane = 0; lane < Lanes; ++lane) {
				const auto& px = bc7_mip0_rgba[lane % TexWidth];
				for (uint32_t c = 0; c < 4u; ++c) {
					const float exp_srgb = c < 3u ? SrgbToLinear(px[c]) : static_cast<float>(px[c]) / 255.0f;
					const float exp_raw  = static_cast<float>(px[c]) / 255.0f;
					Check(Near(srgb_out[lane][c], exp_srgb, 0.005f),
					      "BC7_SRGB linear lane=" + std::to_string(lane) + " c=" + std::to_string(c) + " got=" +
					          std::to_string(srgb_out[lane][c]) + " exp=" + std::to_string(exp_srgb));
					Check(Near(raw_out[lane][c], exp_raw, 0.005f),
					      "BC7_SRGB skip_degamma lane=" + std::to_string(lane) + " c=" + std::to_string(c) + " got=" +
					          std::to_string(raw_out[lane][c]) + " exp=" + std::to_string(exp_raw));
				}
			}
		}
		std::printf("%s: verified BC7_UNORM (RGBA + mip0/mip1) and BC7_SRGB (sRGB + skip_degamma)\n", g_name);
	}

	scheduler.Finish();
	renderer.UnmapMemory(base, bytes);
}

constexpr std::array<uint32_t, 11> TranslatedLoad4 {
    0xbe9403ffu, 0x51010000u, 0x360c008fu, 0x7e0e0280u, 0xf0001f08u, 0x00000206u,
    0x34140084u, 0xbf8c3f70u, 0xe0781000u, 0x8002020au, 0xbf810000u,
};

constexpr std::array<uint32_t, 12> TranslatedLoadMip4 {
    0xbe9403ffu, 0x51020000u, 0x360c0087u, 0x7e0e0280u, 0x7e10020cu, 0xf0041f08u,
    0x00000206u, 0x34140084u, 0xbf8c3f70u, 0xe0781000u, 0x8002020au, 0xbf810000u,
};

constexpr std::array<uint32_t, 15> TranslatedSample4 {
    0xbe9403ffu, 0x51030000u, 0x360c008fu, 0x7e0e0d06u, 0x060e0ef0u, 0x100e0effu, 0x3d800000u,
    0x7e1002f0u, 0xf09c0f08u, 0x00600207u, 0x34140084u, 0xbf8c3f70u, 0xe0781000u, 0x8002020au, 0xbf810000u,
};

constexpr std::array<uint32_t, 19> TranslatedDepthCompare {
    0xbe9403ffu, 0x51040000u, 0x360c008fu, 0x7e0e0d06u, 0x060e0ef0u, 0x100e0effu, 0x3d800000u,
    0x7e1002f0u, 0x7e0c02f0u, 0x7e060280u, 0x7e080280u, 0x7e0a0280u, 0xf0bc0108u, 0x00600206u,
    0x34140084u, 0xbf8c3f70u, 0xe0781000u, 0x8002020au, 0xbf810000u,
};

constexpr std::array<uint32_t, 16> TranslatedDepthComparePcf {
    0xbe9403ffu, 0x51050000u, 0x7e0e02ffu, 0x3d800000u, 0x7e1002f0u, 0x7e0c02f0u,
    0x7e060280u, 0x7e080280u, 0x7e0a0280u, 0xf0bc0108u, 0x00600206u, 0x34140084u,
    0xbf8c3f70u, 0xe0781000u, 0x8002020au, 0xbf810000u,
};

void VerifyTranslatedSpirvHeap(std::span<const uint32_t> code, const std::array<uint32_t, 16>& user,
                               const char* label) {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64u;
	info.host_subgroup_size = 32u;
	info.threads_num[0]     = Lanes;
	info.threads_num[1]     = 1u;
	info.threads_num[2]     = 1u;
	info.thread_ids_num     = 1u;
	const std::vector<uint32_t> words(code.begin(), code.end());
	const std::vector<uint32_t> user_vec(user.begin(), user.end());
	RC::CompileOptions          options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64u;
	options.shader_hash        = 0x6b100u + static_cast<uint64_t>(code[1]);
	options.user_data          = user_vec;
	options.input_info.compute = &info;
	const auto source          = RC::PrepareShaderSource(words, options);
	auto       translated      = RC::TranslateProgram(source.decoded, options);
	const auto plan            = IR::ExtractResourcePlan(translated.program);
	struct MockHeap final: IR::ImageHeapSource {
		bool Acquire(const IR::ImageHeapRequest&, IR::ImageHeapView&) override { return false; }
		bool AcquireList(const IR::ImageHeapList&, IR::ImageHeapView& result) override {
			result = {.slots = 0x200000000ull, .slot_count = 4u};
			return true;
		}
	} mock_heap;
	const IR::SrtRuntime       runtime {.user_data = user, .image_heap = &mock_heap};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization spec;
	const bool                 materialized = IR::MaterializeResources(plan, runtime, snapshot, spec);
	Check(materialized, std::string(label) + ": translator materializes resources");
	if (!materialized) return;
	const bool uses_heap = std::ranges::any_of(spec.images, [](const auto& img) { return img.heap; });
	Check(uses_heap, std::string(label) + ": translator selects the fixed image heap");
	const auto  compiled = RC::CompileProgram(std::move(translated), options, spec, 0u);
	std::string messages;
	Check(!compiled.spirv.empty() && ValidateSpirv(compiled.spirv, messages),
	      std::string(label) + ": translated SPIR-V validates (" + messages + ")");
}

std::array<uint32_t, 4> OutputBufferDesc(uint64_t address) {
	return {static_cast<uint32_t>(address), static_cast<uint32_t>((address >> 32u) & 0xffffu), Lanes * 16u,
	        SwizzleRgba | (static_cast<uint32_t>(Prospero::BufferFormat::k32UInt) << 12u) | (1u << 24u) | (3u << 28u)};
}

std::array<uint32_t, 4> SamplerDesc(uint32_t compare_op, bool linear, bool skip_degamma) {
	const uint32_t w0 = 0x12u | (compare_op << 12u) | (skip_degamma ? (1u << 31u) : 0u);
	const uint32_t w2 = linear ? ((1u << 20u) | (1u << 22u)) : 0u;
	return {w0, 0x1000u, w2, 0u};
}

void CheckTranslatedHeapFormats(GraphicContext& graphics, uint64_t base, uint64_t bytes) {
	const uint64_t code_base   = base + 0x1000u;
	const uint64_t output_addr = base + 0x20000u;
	uint64_t       next_region = base + 0x40000u;
	auto           alloc       = [&](uint64_t size = 0x40000u) {
        const uint64_t addr = next_region;
        next_region += size;
        Check(next_region <= base + bytes, "translated: guest sub-region fits mapping");
        return addr;
	};

	const auto install = [](uint64_t addr, std::span<const uint32_t> code) {
		Memory::WriteBacking(addr, code.data(), code.size_bytes());
		ShaderMapUserData(addr, {.type = Prospero::ShaderBinaryType::kCs,
		                         .code_size_bytes = static_cast<uint32_t>(code.size_bytes())});
		return addr;
	};
	const uint64_t load_addr     = install(code_base + 0x000u, TranslatedLoad4);
	const uint64_t load_mip_addr = install(code_base + 0x100u, TranslatedLoadMip4);
	const uint64_t sample_addr   = install(code_base + 0x200u, TranslatedSample4);
	const uint64_t cmp_addr      = install(code_base + 0x300u, TranslatedDepthCompare);
	const uint64_t pcf_addr      = install(code_base + 0x400u, TranslatedDepthComparePcf);

	std::array<uint16_t, TexWidth * TexHeight> d16_data {};
	std::array<float, TexWidth * TexHeight>    d32_data {};
	for (uint32_t y = 0; y < TexHeight; ++y) {
		for (uint32_t x = 0; x < TexWidth; ++x) {
			d16_data[y * TexWidth + x] = RawD16(x);
			d32_data[y * TexWidth + x] = ExpectedD32(x);
		}
	}

	const auto sample_user = [&](const IR::DescriptorValue& tex, const std::array<uint32_t, 4>& samp) {
		std::array<uint32_t, 16> user {};
		std::copy_n(tex.dwords.begin(), 8u, user.begin());
		const auto out = OutputBufferDesc(output_addr);
		std::copy(out.begin(), out.end(), user.begin() + 8u);
		std::copy(samp.begin(), samp.end(), user.begin() + 12u);
		return user;
	};

	const auto d32_probe_desc =
	    MakeTextureDesc(base + 0x40000u, Prospero::BufferFormat::k32Float, TexWidth, TexHeight,
	                    Prospero::TileMode::kDepth, SwizzleDepth);
	BeginSection();
	VerifyTranslatedSpirvHeap(TranslatedLoad4, sample_user(d32_probe_desc, {}), "translated IMAGE_LOAD");
	VerifyTranslatedSpirvHeap(TranslatedLoadMip4, sample_user(d32_probe_desc, {0u, 0u, 0u, 0u}),
	                          "translated IMAGE_LOAD_MIP");
	VerifyTranslatedSpirvHeap(TranslatedSample4, sample_user(d32_probe_desc, SamplerDesc(0u, false, false)),
	                          "translated IMAGE_SAMPLE_LZ");
	VerifyTranslatedSpirvHeap(TranslatedDepthCompare, sample_user(d32_probe_desc, SamplerDesc(1u, false, false)),
	                          "translated IMAGE_SAMPLE_C_LZ");
	VerifyTranslatedSpirvHeap(TranslatedDepthComparePcf, sample_user(d32_probe_desc, SamplerDesc(1u, true, false)),
	                          "translated IMAGE_SAMPLE_C_LZ PCF");

	RenderContext context(graphics);
	context.InitializeGpu(nullptr);
	Memory::InstallGpuResources(&context);
	context.GetGpu().SendCommandSync([&] {
		context.MapMemory(base, bytes);
		CommandProcessor cp(context, 0);
		cp.BufferInit();
		auto& shaders   = cp.GetShCtx();
		auto& cache     = context.GetBufferCache();
		auto& scheduler = context.GetCommandScheduler();
		auto& heap      = context.GetImageHeap();
		const auto dispatch_and_read = [&](uint64_t shader_addr, const std::array<uint32_t, 16>& user) {
			std::array<uint32_t, Lanes * 4u> sentinel {};
			sentinel.fill(0xdeadbeefu);
			Memory::WriteBacking(output_addr, sentinel.data(), sizeof(sentinel));
			cache.InvalidateMemory(output_addr, sizeof(sentinel));
			shaders.SetCsShader({.data_addr = shader_addr,
			                     .num_thread_x = Lanes,
			                     .num_thread_y = 1u,
			                     .num_thread_z = 1u,
			                     .wave_size = 64u,
			                     .user_sgpr = 16u});
			for (uint32_t i = 0; i < 16u; ++i) shaders.SetCsUserSgpr(i, user[i]);
			cp.DispatchDirect(1u, 1u, 1u, 0x41u);
			cache.ReadMemory(output_addr, sizeof(sentinel));
			std::vector<std::array<float, 4>> out(Lanes);
			Check(Memory::TryReadBacking(output_addr, out.data(), out.size() * sizeof(std::array<float, 4>)),
			      "translated: read back GPU dispatch output");
			return out;
		};

		const uint64_t alloc_before = heap.GetHeapStats().allocations;

		struct DepthCase {
			const char*            label;
			vk::Format             vk_format;
			Prospero::BufferFormat guest_format;
			uint32_t               bpp;
			bool                   has_stencil;
			bool                   is_d16;
		};
		const std::array<DepthCase, 3> depth_cases {{
		    {"translated D16Unorm target", vk::Format::eD16Unorm, Prospero::BufferFormat::k16UNorm, 2u, false, true},
		    {"translated D32Sfloat target", vk::Format::eD32Sfloat, Prospero::BufferFormat::k32Float, 4u, false, false},
		    {"translated D32SfloatS8Uint target", vk::Format::eD32SfloatS8Uint, Prospero::BufferFormat::k32Float, 4u,
		     true, false},
		}};
		for (const auto& dc: depth_cases) {
			BeginSection();
			const uint64_t addr      = alloc(0x80000u);
			const auto     data_span = dc.is_d16 ? std::span<const std::byte>(std::as_bytes(std::span(d16_data)))
			                                     : std::span<const std::byte>(std::as_bytes(std::span(d32_data)));
			(void)CreateDepthTargetWithValues(context, graphics, scheduler, addr, dc.vk_format, dc.guest_format, dc.bpp,
			                                  data_span, dc.has_stencil);
			const auto desc = MakeTextureDesc(addr, dc.guest_format, TexWidth, TexHeight, Prospero::TileMode::kDepth,
			                                  SwizzleDepth);
			const auto loaded  = dispatch_and_read(load_addr, sample_user(desc, {}));
			const auto sampled = dispatch_and_read(sample_addr, sample_user(desc, SamplerDesc(0u, false, false)));
			const auto cmp_lt  = dispatch_and_read(cmp_addr, sample_user(desc, SamplerDesc(1u, false, false)));
			const auto cmp_gt  = dispatch_and_read(cmp_addr, sample_user(desc, SamplerDesc(4u, false, false)));
			const auto cmp_pcf = dispatch_and_read(pcf_addr, sample_user(desc, SamplerDesc(1u, true, false)));
			for (uint32_t lane = 0; lane < Lanes; ++lane) {
				const float expected = dc.is_d16 ? ExpectedD16(lane % TexWidth) : ExpectedD32(lane % TexWidth);
				const bool  odd      = (lane & 1u) != 0u;
				Check(Near(loaded[lane][0], expected, 1e-4f),
				      std::string(dc.label) + " IMAGE_LOAD lane=" + std::to_string(lane) + " got=" +
				          std::to_string(loaded[lane][0]) + " exp=" + std::to_string(expected));
				Check(Near(sampled[lane][0], expected, 1e-4f),
				      std::string(dc.label) + " IMAGE_SAMPLE_LZ lane=" + std::to_string(lane) + " got=" +
				          std::to_string(sampled[lane][0]) + " exp=" + std::to_string(expected));
				Check(Near(cmp_lt[lane][0], odd ? 1.0f : 0.0f, 1e-4f),
				      std::string(dc.label) + " IMAGE_SAMPLE_C_LZ LESS lane=" + std::to_string(lane) + " got=" +
				          std::to_string(cmp_lt[lane][0]));
				Check(Near(cmp_gt[lane][0], odd ? 0.0f : 1.0f, 1e-4f),
				      std::string(dc.label) + " IMAGE_SAMPLE_C_LZ GREATER lane=" + std::to_string(lane) + " got=" +
				          std::to_string(cmp_gt[lane][0]));
			}
			Check(Near(cmp_pcf[0][0], 0.5f, 0.05f),
			      std::string(dc.label) + " IMAGE_SAMPLE_C_LZ linear PCF got=" + std::to_string(cmp_pcf[0][0]));
			std::printf("%s: verified %s via CommandProcessor::DispatchDirect\n", g_name, dc.label);
		}

		for (const bool is_d16: {true, false}) {
			BeginSection();
			const auto     format = is_d16 ? Prospero::BufferFormat::k16UNorm : Prospero::BufferFormat::k32Float;
			const uint64_t addr   = alloc(0x40000u);
			TileSizeAlign  lin_total {};
			TileSizeOffset lin_offsets[16] {};
			TilePaddedSize lin_padded[16] {};
			TileGetTextureSize(format, TexWidth, TexHeight, 1u, Prospero::TileMode::kLinear, &lin_total, lin_offsets,
			                   lin_padded);
			std::vector<uint8_t> lin_payload(lin_total.size, 0u);
			const uint32_t       stride = lin_padded[0].width;
			for (uint32_t y = 0; y < TexHeight; ++y) {
				if (is_d16) {
					std::memcpy(lin_payload.data() + lin_offsets[0].offset +
					                static_cast<size_t>(y) * stride * sizeof(uint16_t),
					            d16_data.data() + y * TexWidth, TexWidth * sizeof(uint16_t));
				} else {
					std::memcpy(lin_payload.data() + lin_offsets[0].offset +
					                static_cast<size_t>(y) * stride * sizeof(float),
					            d32_data.data() + y * TexWidth, TexWidth * sizeof(float));
				}
			}
			Memory::WriteBacking(addr, lin_payload.data(), lin_payload.size());
			cache.InvalidateMemory(addr, lin_payload.size());
			const auto desc =
			    MakeTextureDesc(addr, format, TexWidth, TexHeight, Prospero::TileMode::kLinear, SwizzleDepth);
			const auto color_loaded = dispatch_and_read(load_addr, sample_user(desc, {}));
			const auto cmp_lt       = dispatch_and_read(cmp_addr, sample_user(desc, SamplerDesc(1u, false, false)));
			const auto cmp_gt       = dispatch_and_read(cmp_addr, sample_user(desc, SamplerDesc(4u, false, false)));
			for (uint32_t lane = 0; lane < Lanes; ++lane) {
				const float expected = is_d16 ? ExpectedD16(lane % TexWidth) : ExpectedD32(lane % TexWidth);
				const bool  odd      = (lane & 1u) != 0u;
				Check(Near(color_loaded[lane][0], expected, 1e-4f),
				      std::string(is_d16 ? "translated R16Unorm->D16" : "translated R32Sfloat->D32") +
				          " color IMAGE_LOAD lane=" + std::to_string(lane));
				Check(Near(cmp_lt[lane][0], odd ? 1.0f : 0.0f, 1e-4f),
				      std::string(is_d16 ? "translated R16Unorm->D16" : "translated R32Sfloat->D32") +
				          " compare LESS lane=" + std::to_string(lane) + " got=" + std::to_string(cmp_lt[lane][0]));
				Check(Near(cmp_gt[lane][0], odd ? 0.0f : 1.0f, 1e-4f),
				      std::string(is_d16 ? "translated R16Unorm->D16" : "translated R32Sfloat->D32") +
				          " compare GREATER lane=" + std::to_string(lane) + " got=" + std::to_string(cmp_gt[lane][0]));
			}
			std::printf("%s: verified %s color-to-depth promotion via CommandProcessor::DispatchDirect\n", g_name,
			            is_d16 ? "R16Unorm -> D16Unorm" : "R32Sfloat -> D32Sfloat");
		}

		if (graphics.physical_device.getFeatures().textureCompressionBC) {
			const std::array<uint8_t, 16> checker_indices {0, 15, 0, 15, 0, 15, 0, 15, 0, 15, 0, 15, 0, 15, 0, 15};
			for (const bool is_signed: {false, true}) {
				BeginSection();
				const auto format = is_signed ? Prospero::BufferFormat::kBc6SFloat : Prospero::BufferFormat::kBc6UFloat;
				std::array<uint8_t, 64>                    payload {};
				std::array<std::array<float, 4>, TexWidth> expected {};
				for (uint32_t b = 0; b < 4u; ++b) {
					const std::array<int32_t, 3> ep0 = is_signed
					                                       ? std::array<int32_t, 3> {-240 + static_cast<int32_t>(b) * 20,
					                                                                 208 + static_cast<int32_t>(b) * 16,
					                                                                 -176 - static_cast<int32_t>(b) * 12}
					                                       : std::array<int32_t, 3> {496 + static_cast<int32_t>(b) * 12,
					                                                                 528 + static_cast<int32_t>(b) * 8,
					                                                                 464 + static_cast<int32_t>(b) * 16};
					const std::array<int32_t, 3> ep1 = is_signed
					                                       ? std::array<int32_t, 3> {272 - static_cast<int32_t>(b) * 12,
					                                                                 -208 + static_cast<int32_t>(b) * 16,
					                                                                 224 - static_cast<int32_t>(b) * 12}
					                                       : std::array<int32_t, 3> {576 - static_cast<int32_t>(b) * 12,
					                                                                 432 + static_cast<int32_t>(b) * 20,
					                                                                 600 - static_cast<int32_t>(b) * 10};
					const auto block = MakeBc6hMode11Block(ep0, ep1, checker_indices);
					std::memcpy(payload.data() + b * 16u, block.data(), 16u);
					for (uint32_t lx = 0; lx < 4u; ++lx) {
						const auto& ep        = (lx & 1u) == 0u ? ep0 : ep1;
						expected[b * 4u + lx] = {Bc6hEndpointFloat(ep[0], is_signed), Bc6hEndpointFloat(ep[1], is_signed),
						                         Bc6hEndpointFloat(ep[2], is_signed), 1.0f};
					}
				}
				const uint64_t addr = alloc(0x40000u);
				Memory::WriteBacking(addr, payload.data(), payload.size());
				cache.InvalidateMemory(addr, payload.size());
				const auto desc    = MakeTextureDesc(addr, format, TexWidth, TexHeight);
				const auto loaded  = dispatch_and_read(load_addr, sample_user(desc, {}));
				const auto sampled = dispatch_and_read(sample_addr, sample_user(desc, SamplerDesc(0u, false, false)));
				for (uint32_t lane = 0; lane < Lanes; ++lane) {
					const auto& exp = expected[lane % TexWidth];
					for (uint32_t c = 0; c < 4u; ++c) {
						const float tol = std::max(0.02f, std::fabs(exp[c]) * 0.01f);
						Check(Near(loaded[lane][c], exp[c], tol),
						      std::string(is_signed ? "translated BC6H_SFLOAT" : "translated BC6H_UFLOAT") +
						          " IMAGE_LOAD lane=" + std::to_string(lane) + " c=" + std::to_string(c) + " got=" +
						          std::to_string(loaded[lane][c]) + " exp=" + std::to_string(exp[c]));
						Check(Near(sampled[lane][c], exp[c], tol),
						      std::string(is_signed ? "translated BC6H_SFLOAT" : "translated BC6H_UFLOAT") +
						          " IMAGE_SAMPLE_LZ lane=" + std::to_string(lane) + " c=" + std::to_string(c) +
						          " got=" + std::to_string(sampled[lane][c]) + " exp=" + std::to_string(exp[c]));
					}
				}
				std::printf("%s: verified translated %s via CommandProcessor::DispatchDirect\n", g_name,
				            is_signed ? "BC6H_SFLOAT" : "BC6H_UFLOAT");
			}

			TileSizeAlign  bc7_total {};
			TileSizeOffset bc7_offsets[16] {};
			TilePaddedSize bc7_padded[16] {};
			TileGetTextureSize(Prospero::BufferFormat::kBc7UNorm, TexWidth, TexHeight, 2u,
			                   Prospero::TileMode::kLinear, &bc7_total, bc7_offsets, bc7_padded);
			std::vector<uint8_t>                         bc7_payload(bc7_total.size, 0u);
			std::array<std::array<uint8_t, 4>, TexWidth> bc7_mip0_rgba {};
			std::array<std::array<uint8_t, 4>, 8>        bc7_mip1_rgba {};
			for (uint32_t b = 0; b < 4u; ++b) {
				const std::array<uint8_t, 4> ep0 {static_cast<uint8_t>(48u + b * 28u), static_cast<uint8_t>(216u - b * 24u),
				                                  static_cast<uint8_t>(92u + b * 20u), static_cast<uint8_t>(80u + b * 36u)};
				const std::array<uint8_t, 4> ep1 {static_cast<uint8_t>(196u - b * 18u), static_cast<uint8_t>(52u + b * 32u),
				                                  static_cast<uint8_t>(232u - b * 28u), static_cast<uint8_t>(240u - b * 16u)};
				const auto block = MakeBc7Mode6Block(ep0, ep1, checker_indices);
				std::memcpy(bc7_payload.data() + bc7_offsets[0].offset + b * 16u, block.data(), 16u);
				for (uint32_t lx = 0; lx < 4u; ++lx) bc7_mip0_rgba[b * 4u + lx] = (lx & 1u) == 0u ? ep0 : ep1;
			}
			for (uint32_t b = 0; b < 2u; ++b) {
				const std::array<uint8_t, 4> ep0 {static_cast<uint8_t>(20u + b * 96u), static_cast<uint8_t>(176u - b * 56u),
				                                  static_cast<uint8_t>(236u - b * 76u), static_cast<uint8_t>(192u - b * 48u)};
				const std::array<uint8_t, 4> ep1 {static_cast<uint8_t>(224u - b * 76u), static_cast<uint8_t>(36u + b * 84u),
				                                  static_cast<uint8_t>(60u + b * 64u), static_cast<uint8_t>(104u + b * 56u)};
				const auto block = MakeBc7Mode6Block(ep0, ep1, checker_indices);
				std::memcpy(bc7_payload.data() + bc7_offsets[1].offset + b * 16u, block.data(), 16u);
				for (uint32_t lx = 0; lx < 4u; ++lx) bc7_mip1_rgba[b * 4u + lx] = (lx & 1u) == 0u ? ep0 : ep1;
			}
			BeginSection();
			const uint64_t unorm_addr = alloc(0x40000u);
			Memory::WriteBacking(unorm_addr, bc7_payload.data(), bc7_payload.size());
			cache.InvalidateMemory(unorm_addr, bc7_payload.size());
			const auto unorm_desc = MakeTextureDesc(unorm_addr, Prospero::BufferFormat::kBc7UNorm, TexWidth, TexHeight,
			                                        Prospero::TileMode::kLinear, SwizzleRgba, 1u);
			const auto mip0_out = dispatch_and_read(load_mip_addr, sample_user(unorm_desc, {0u, 0u, 0u, 0u}));
			const auto mip1_out = dispatch_and_read(load_mip_addr, sample_user(unorm_desc, {1u, 0u, 0u, 0u}));
			for (uint32_t lane = 0; lane < Lanes; ++lane) {
				for (uint32_t c = 0; c < 4u; ++c) {
					const float e0 = static_cast<float>(bc7_mip0_rgba[lane % 8u][c]) / 255.0f;
					const float e1 = static_cast<float>(bc7_mip1_rgba[lane % 8u][c]) / 255.0f;
					Check(Near(mip0_out[lane][c], e0, 0.005f),
					      "translated BC7_UNORM mip0 lane=" + std::to_string(lane) + " c=" + std::to_string(c));
					Check(Near(mip1_out[lane][c], e1, 0.005f),
					      "translated BC7_UNORM mip1 lane=" + std::to_string(lane) + " c=" + std::to_string(c));
				}
			}

			BeginSection();
			const uint64_t srgb_addr = alloc(0x40000u);
			TileSizeAlign  srgb_total {};
			TileSizeOffset srgb_offsets[16] {};
			TilePaddedSize srgb_padded[16] {};
			TileGetTextureSize(Prospero::BufferFormat::kBc7Srgb, TexWidth, TexHeight, 1u, Prospero::TileMode::kLinear,
			                   &srgb_total, srgb_offsets, srgb_padded);
			std::vector<uint8_t> srgb_payload(srgb_total.size, 0u);
			std::memcpy(srgb_payload.data() + srgb_offsets[0].offset, bc7_payload.data() + bc7_offsets[0].offset,
			            4u * 16u);
			Memory::WriteBacking(srgb_addr, srgb_payload.data(), srgb_payload.size());
			cache.InvalidateMemory(srgb_addr, srgb_payload.size());
			const auto srgb_desc = MakeTextureDesc(srgb_addr, Prospero::BufferFormat::kBc7Srgb, TexWidth, TexHeight);
			const auto srgb_out  = dispatch_and_read(sample_addr, sample_user(srgb_desc, SamplerDesc(0u, false, false)));
			const auto raw_out   = dispatch_and_read(sample_addr, sample_user(srgb_desc, SamplerDesc(0u, false, true)));
			for (uint32_t lane = 0; lane < Lanes; ++lane) {
				const auto& px = bc7_mip0_rgba[lane % TexWidth];
				for (uint32_t c = 0; c < 4u; ++c) {
					const float exp_srgb = c < 3u ? SrgbToLinear(px[c]) : static_cast<float>(px[c]) / 255.0f;
					const float exp_raw  = static_cast<float>(px[c]) / 255.0f;
					Check(Near(srgb_out[lane][c], exp_srgb, 0.005f),
					      "translated BC7_SRGB linear lane=" + std::to_string(lane) + " c=" + std::to_string(c) +
					          " got=" + std::to_string(srgb_out[lane][c]) + " exp=" + std::to_string(exp_srgb));
					Check(Near(raw_out[lane][c], exp_raw, 0.005f),
					      "translated BC7_SRGB skip_degamma lane=" + std::to_string(lane) + " c=" + std::to_string(c) +
					          " got=" + std::to_string(raw_out[lane][c]) + " exp=" + std::to_string(exp_raw));
				}
			}
			std::printf("%s: verified translated BC7_UNORM (mip0/mip1) and BC7_SRGB (sRGB + skip_degamma)\n", g_name);
		}

		Check(heap.GetHeapStats().allocations > alloc_before,
		      "translated dispatches allocated live slots in the production fixed image heap");
		context.UnmapMemory(base, bytes);
		scheduler.Finish();
	});
	Memory::InstallGpuResources(nullptr);
	context.ShutdownGpu();
}

}

extern "C" int RunKytyImageHeapDepthAndBcTest() {
	g_failures = 0;
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(true, true)) {
		std::fprintf(stderr, "%s: %s\n", g_name, unavailable);
		return std::getenv("ANYPS5_REQUIRE_VULKAN") ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) return 1;
	void*              guest = nullptr;
	constexpr uint64_t bytes = 0x1000000u;
	if (sceKernelMapFlexibleMemory(&guest, bytes, 3, 0) != 0 || guest == nullptr) {
		Check(false, "map guest backing for depth and BC format tests");
		return Finish();
	}
	const auto address = reinterpret_cast<uint64_t>(guest);
	if (ClassifyGuestMapping(address, bytes) == GuestMappingSpace::CpuOnly) {
		(void)sceKernelMunmap(address, bytes);
		std::fprintf(stderr, "%s: guest allocation at %p lies outside GPU address ranges\n", g_name, guest);
		return 77;
	}
	CheckDepthAndBcHeapDirect(gpu.graphics, address, bytes);
	CheckTranslatedHeapFormats(gpu.graphics, address, bytes);
	Check(sceKernelMunmap(address, bytes) == 0, "unmap test backing");
	return Finish();
}
