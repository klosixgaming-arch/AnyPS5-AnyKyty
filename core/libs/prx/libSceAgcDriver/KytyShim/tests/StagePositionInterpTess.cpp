#include "TestVulkanDevice.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/passes/ShaderInfoCollection.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace IR         = Recompiler::IR;

constexpr const char* Name = "kyty_shim_stage_position_interp_tess";

uint32_t g_failures = 0;

void Require(bool ok, const std::string& what) {
	if (ok) return;
	std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
	std::abort();
}

void Check(bool ok, const std::string& what) {
	if (ok) return;
	if (g_failures++ < 16) std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
}

void ValidateAndDisassemble(const std::vector<uint32_t>& spirv, const std::string& label, std::string& text) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* msg) {
		messages += msg;
		messages += '\n';
	});
	spvtools::ValidatorOptions options;
	options.SetUniformBufferStandardLayout(true);
	options.SetScalarBlockLayout(true);
	Require(tools.Validate(spirv.data(), spirv.size(), options), label + ": SPIR-V validation failed:\n" + messages);
	Require(tools.Disassemble(spirv, &text, SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES),
	        label + ": SPIR-V disassembly failed");
}

void TestVertexPositionInvariant() {
	constexpr std::array<uint32_t, 7> VertexPosCode {
	    0x7e000280u, 0x7e020280u, 0x7e040280u, 0x7e0602f2u,
	    0xf80008cfu, 0x03020100u, 0xbf810000u,
	};
	ShaderVertexInputInfo vertex {};
	vertex.logical_stage = ShaderType::Vertex;
	vertex.wave_size     = 64u;
	std::array<uint32_t, 4> user_data {};
	Recompiler::CompileOptions options {};
	options.stage              = ShaderType::Vertex;
	options.wave_size          = 64u;
	options.user_data_base     = 0u;
	options.user_data          = user_data;
	options.shader_hash        = 0x28210001ull;
	options.input_info.vertex  = &vertex;
	const auto                 source     = Recompiler::PrepareShaderSource(VertexPosCode, options);
	auto                       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto                 plan       = IR::ExtractResourcePlan(translated.program);
	const IR::SrtRuntime       runtime {.user_data = user_data};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Require(IR::MaterializeResources(plan, runtime, snapshot, specialization), "vertex materialization failed");
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
	std::string text;
	ValidateAndDisassemble(compiled.spirv, "VertexPositionInvariant", text);
	Check(text.find("OpMemberDecorate %gl_PerVertex 0 Invariant") != std::string::npos ||
	          text.find(" 0 Invariant") != std::string::npos,
	      "vertex Position output missing Invariant decoration");
}

void TestMeshPositionInvariant() {
	constexpr std::array<uint32_t, 20> MeshPosCode {
	    0xbefc03ffu, 0x00001003u, 0xbf900009u, 0x7e0202f3u, 0x7e0402f3u, 0x7e060280u, 0x7e0802f2u,
	    0x7e0c02ffu, 0x40400000u, 0x7d840a81u, 0x02020d01u, 0x7d840a82u, 0x02040d02u, 0x7e0e02ffu,
	    0x00200400u, 0xf80000cfu, 0x04030201u, 0xf8000941u, 0x00000007u, 0xbf810000u,
	};
	ShaderVertexInputInfo vertex {};
	vertex.logical_stage              = ShaderType::Mesh;
	vertex.wave_size                  = 64u;
	vertex.mesh.lds_size_dwords       = 128u;
	vertex.mesh.threads_num[0]        = 64u;
	vertex.mesh.threads_num[1]        = 1u;
	vertex.mesh.threads_num[2]        = 1u;
	vertex.mesh.host_subgroup_size    = 32u;
	vertex.mesh.vertices_per_group    = 3u;
	vertex.mesh.primitives_per_group  = 1u;
	vertex.mesh.max_vertices          = 64u;
	vertex.mesh.max_primitives        = 1u;
	vertex.mesh.input_primitive       = static_cast<uint32_t>(Prospero::PrimitiveType::kTriList);
	vertex.mesh.output_primitive_size = 3u;
	vertex.mesh.fast_launch           = false;

	std::array<uint32_t, 2>    user_data {};
	Recompiler::Spirv::Profile profile {};
	Recompiler::CompileOptions options {};
	options.stage             = ShaderType::Mesh;
	options.wave_size         = 64u;
	options.user_data_base    = 8u;
	options.user_data         = user_data;
	options.shader_hash       = 0x28210002ull;
	options.profile           = &profile;
	options.input_info.vertex = &vertex;

	const auto                 source     = Recompiler::PrepareShaderSource(MeshPosCode, options);
	auto                       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto                 plan       = IR::ExtractResourcePlan(translated.program);
	const IR::SrtRuntime       runtime {};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Require(IR::MaterializeResources(plan, runtime, snapshot, specialization), "mesh materialization failed");
	const auto compiled =
	    Recompiler::CompileProgram(std::move(translated), options, specialization, IR::PushData::MeshDrawDwordCount);
	std::string text;
	ValidateAndDisassemble(compiled.spirv, "MeshPositionInvariant", text);
	Check(text.find("BuiltIn Position") != std::string::npos && text.find("Invariant") != std::string::npos,
	      "mesh Position output missing Invariant decoration");
}

void TestPerVertexInterpolationUsesVertexDeltas() {
	IR::Program program;
	program.stage     = ShaderType::Pixel;
	program.wave_size = 64u;
	program.block_storage.push_back(std::make_unique<IR::Block>());
	auto& block       = *program.block_storage.back();
	program.blocks.push_back(&block);
	block.terminator.kind = Recompiler::CFG::TerminatorKind::Return;

	auto& attr   = block.AppendNewInst(IR::ValueOpcode::GetAttribute, {IR::Value(0u), IR::Value(0u)});
	auto& attr_f = block.AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&attr)});
	auto& p0     = block.AppendNewInst(IR::ValueOpcode::GetInterpolationParameter,
	                                   {IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& p0_f   = block.AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&p0)});
	auto& sum    = block.AppendNewInst(IR::ValueOpcode::FPAdd32, {IR::Value(&attr_f), IR::Value(&p0_f)});
	auto& sum_u  = block.AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&sum)});
	auto& vec4   = block.AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                                   {IR::Value(&sum_u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	program.export_info.push_back({IR::ExportTargetKind::Mrt, 0u, 0xfu, false, false});
	block.AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec4), IR::Value(true)},
	                    std::bit_cast<uint64_t>(IR::ExportFlags {.index = 0u}));

	ShaderPixelInputInfo pixel {};
	pixel.wave_size                 = 64u;
	pixel.input_num                 = 1u;
	pixel.custom_interpolation_mask = 1u;
	pixel.target_shader_mask        = 0xfu;
	pixel.target_output_mode[0]     = 9u;
	pixel.target_export_mapping.fill(Prospero::ColorComponentMapping {});

	program.srt_plan_complete          = true;
	program.resource_tracking_complete = true;
	IR::CollectShaderInfo(program, {.pixel = &pixel});

	const Recompiler::Spirv::Profile profile {};
	const auto spirv = Recompiler::Spirv::EmitProgram(program, {.pixel = &pixel},
	                                                  IR::PushData::PixelStart, profile);
	std::string text;
	ValidateAndDisassemble(spirv, "PerVertexDeltas", text);
	Check(text.find("PerVertexKHR") != std::string::npos,
	      "expected PerVertexKHR interface for GetAttribute + GetInterpolationParameter");
	Check(text.find("OpFSub") != std::string::npos && text.find("Fma") != std::string::npos,
	      "PerVertexKHR attribute interpolation did not emit FSub + Fma deltas");
}

std::string CompileTessIr(bool constant_address, uint32_t attr_offset, uint32_t stride = 64u,
                          bool use_or = false) {
	IR::Program program;
	program.stage     = ShaderType::TessellationControl;
	program.wave_size = 64u;
	program.block_storage.push_back(std::make_unique<IR::Block>());
	auto& block       = *program.block_storage.back();
	program.blocks.push_back(&block);
	block.terminator.kind = Recompiler::CFG::TerminatorKind::Return;

	IR::Value addr = IR::Value(attr_offset);
	if (!constant_address) {
		auto& lane = block.AppendNewInst(IR::ValueOpcode::LaneId);
		auto& mul  = block.AppendNewInst(IR::ValueOpcode::IMul32, {IR::Value(&lane), IR::Value(16u)});
		addr       = IR::Value(&block.AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&mul), IR::Value(attr_offset)}));
	} else {
		auto& lane = block.AppendNewInst(IR::ValueOpcode::LaneId);
		auto& scaled =
		    std::has_single_bit(stride)
		        ? block.AppendNewInst(IR::ValueOpcode::ShiftLeftLogical32,
		                              {IR::Value(&lane), IR::Value(static_cast<uint32_t>(std::countr_zero(stride)))})
		        : block.AppendNewInst(IR::ValueOpcode::IMul32, {IR::Value(&lane), IR::Value(stride)});
		auto& sum = block.AppendNewInst(use_or ? IR::ValueOpcode::BitwiseOr32 : IR::ValueOpcode::IAdd32,
		                                {IR::Value(&scaled), IR::Value(attr_offset)});
		addr      = IR::Value(&sum);
	}
	auto& loaded = block.AppendNewInst(
	    IR::ValueOpcode::GetTessellationAttribute,
	    {IR::Value(static_cast<uint32_t>(IR::TessellationAttribute::ControlInput)), addr, IR::Value(true)});
	block.AppendNewInst(
	    IR::ValueOpcode::SetTessellationAttribute,
	    {IR::Value(static_cast<uint32_t>(IR::TessellationAttribute::ControlOutput)), IR::Value(attr_offset),
	     IR::Value(&loaded), IR::Value(true)});

	ShaderTessellationInputInfo tess {};
	tess.domain                = 1u;
	tess.input_control_points  = 3u;
	tess.output_control_points = 3u;
	tess.ls_stride             = stride;
	tess.hs_stride             = stride;
	tess.patch_base            = 0x7fc0u;
	tess.patch_size            = 16u;
	ShaderVertexInputInfo vertex {};
	vertex.logical_stage = ShaderType::TessellationControl;
	vertex.wave_size     = 64u;
	vertex.tess          = tess;

	program.srt_plan_complete          = true;
	program.resource_tracking_complete = true;
	IR::CollectShaderInfo(program, {.vertex = &vertex});

	const Recompiler::Spirv::Profile profile {};
	const auto spirv = Recompiler::Spirv::EmitProgram(program, {.vertex = &vertex}, 0u, profile);
	std::string text;
	ValidateAndDisassemble(spirv, constant_address ? "TessConstIndex" : "TessDynIndex", text);
	return text;
}

void TestConstantTessellationIndices() {
	for (uint32_t attr = 0u; attr < 4u; attr++) {
		for (uint32_t comp = 0u; comp < 4u; comp++) {
			const uint32_t offset   = attr * 16u + comp * 4u;
			const auto     const_ir = CompileTessIr(true, offset, 64u, true);
			Check(const_ir.find("OpUMod") == std::string::npos &&
			          const_ir.find("OpUDiv") == std::string::npos,
			      "pow2 stride tessellation offset emitted runtime OpUMod/OpUDiv at offset " +
			          std::to_string(offset));
		}
	}
	const auto non_pow2_const = CompileTessIr(true, 20u, 48u, false);
	Check(non_pow2_const.find("OpUMod") == std::string::npos &&
	          non_pow2_const.find("OpUDiv") == std::string::npos,
	      "non-pow2 stride tessellation offset emitted runtime OpUMod/OpUDiv");
	const auto dyn_pow2 = CompileTessIr(false, 12u, 64u);
	Check(dyn_pow2.find("OpUMod") == std::string::npos &&
	          dyn_pow2.find("OpUDiv") == std::string::npos &&
	          dyn_pow2.find("OpBitwiseAnd") != std::string::npos,
	      "pow2 varying tessellation offset should use BitwiseAnd/Shift instead of OpUMod/OpUDiv");
	const auto dyn_non_pow2 = CompileTessIr(false, 12u, 48u);
	Check(dyn_non_pow2.find("OpUMod") != std::string::npos &&
	          dyn_non_pow2.find("OpUDiv") != std::string::npos,
	      "non-pow2 varying tessellation offset lost runtime OpUMod/OpUDiv");

	{
		IR::Program program;
		program.stage     = ShaderType::TessellationControl;
		program.wave_size = 64u;
		program.block_storage.push_back(std::make_unique<IR::Block>());
		auto& block       = *program.block_storage.back();
		program.blocks.push_back(&block);
		block.terminator.kind = Recompiler::CFG::TerminatorKind::Return;

		block.AppendNewInst(
		    IR::ValueOpcode::SetTessellationAttribute,
		    {IR::Value(static_cast<uint32_t>(IR::TessellationAttribute::ControlOutput)), IR::Value(0u),
		     IR::Value(0x3f800000u), IR::Value(true)});
		auto& lane      = block.AppendNewInst(IR::ValueOpcode::LaneId);
		auto& off       = block.AppendNewInst(IR::ValueOpcode::ShiftLeftLogical32, {IR::Value(&lane), IR::Value(2u)});
		auto& patch_off = block.AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&off), IR::Value(0x7fc0u)});
		block.AppendNewInst(
		    IR::ValueOpcode::SetTessellationAttribute,
		    {IR::Value(static_cast<uint32_t>(IR::TessellationAttribute::PatchOutput)), IR::Value(&patch_off),
		     IR::Value(0x3f800000u), IR::Value(true)});

		ShaderTessellationInputInfo tess {};
		tess.domain                = 1u;
		tess.input_control_points  = 3u;
		tess.output_control_points = 3u;
		tess.ls_stride             = 48u;
		tess.hs_stride             = 48u;
		tess.patch_base            = 0x7fc0u;
		tess.patch_size            = 32u;
		ShaderVertexInputInfo vertex {};
		vertex.logical_stage = ShaderType::TessellationControl;
		vertex.wave_size     = 64u;
		vertex.tess          = tess;

		program.srt_plan_complete          = true;
		program.resource_tracking_complete = true;
		IR::CollectShaderInfo(program, {.vertex = &vertex});
		const Recompiler::Spirv::Profile profile {};
		const auto spirv = Recompiler::Spirv::EmitProgram(program, {.vertex = &vertex}, 0u, profile);
		std::string text;
		ValidateAndDisassemble(spirv, "TessDynPatchAndInvocationId", text);
		Check(text.find("BuiltIn InvocationId") != std::string::npos,
		      "HS ControlOutput store missing BuiltIn InvocationId");
		Check(text.find("Patch") != std::string::npos,
		      "dynamic PatchOutput store missing Patch decoration");
	}
}

size_t CountSubstring(const std::string& haystack, const char* needle) {
	size_t count = 0;
	size_t pos   = 0;
	const auto len = std::strlen(needle);
	while ((pos = haystack.find(needle, pos)) != std::string::npos) {
		++count;
		pos += len;
	}
	return count;
}

void TestSharedBarycentricInterpolation() {
	for (const bool at_sample: {false, true}) {
		IR::Program program;
		program.stage     = ShaderType::Pixel;
		program.wave_size = 64u;
		program.block_storage.push_back(std::make_unique<IR::Block>());
		auto& block       = *program.block_storage.back();
		program.blocks.push_back(&block);
		block.terminator.kind = Recompiler::CFG::TerminatorKind::Return;

		const auto kind = at_sample ? IR::StageInputKind::BaryCoordSmoothSample
		                            : IR::StageInputKind::BaryCoordSmoothCentroid;
		auto& i_val = block.AppendNewInst(
		    IR::ValueOpcode::GetBuiltin,
		    {IR::Value(static_cast<uint32_t>(kind)), IR::Value(0u)});
		auto& j_val = block.AppendNewInst(
		    IR::ValueOpcode::GetBuiltin,
		    {IR::Value(static_cast<uint32_t>(kind)), IR::Value(1u)});
		auto& out = block.AppendNewInst(
		    IR::ValueOpcode::CompositeConstructU32x4,
		    {IR::Value(&i_val), IR::Value(&j_val), IR::Value(0u), IR::Value(0x3f800000u)});
		program.export_info.push_back({IR::ExportTargetKind::Mrt, 0u, 0xfu, false, false});
		block.AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out), IR::Value(true)},
		                    std::bit_cast<uint64_t>(IR::ExportFlags {.index = 0u}));

		ShaderPixelInputInfo pixel {};
		pixel.wave_size             = 64u;
		pixel.target_shader_mask    = 0xfu;
		pixel.target_output_mode[0] = 9u;
		pixel.target_export_mapping.fill(Prospero::ColorComponentMapping {});

		program.srt_plan_complete          = true;
		program.resource_tracking_complete = true;
		IR::CollectShaderInfo(program, {.pixel = &pixel});
		const Recompiler::Spirv::Profile profile {};
		const auto spirv = Recompiler::Spirv::EmitProgram(program, {.pixel = &pixel},
		                                                  IR::PushData::PixelStart, profile);
		std::string text;
		ValidateAndDisassemble(spirv, at_sample ? "SharedSampleBary" : "SharedCentroidBary", text);
		const char* op = at_sample ? "InterpolateAtSample"
		                           : "InterpolateAtCentroid";
		const auto cnt = CountSubstring(text, op);
		if (cnt != 1u) {
			std::fprintf(stderr, "SharedBary(%d) count=%zu disasm:\n%s\n", at_sample ? 1 : 0, cnt, text.c_str());
		}
		Check(cnt == 1u,
		      std::string("expected exactly 1 ") + op + " in pixel block");
		Check(text.find("OpCompositeExtract") != std::string::npos,
		      "expected OpCompositeExtract for shared barycentrics");
	}
}

void TestCrossBlockAndCombinedBarycentricInterpolation() {
	{
		IR::Program program;
		program.stage     = ShaderType::Pixel;
		program.wave_size = 64u;
		std::array<IR::Block*, 4> blocks {};
		for (uint32_t i = 0; i < 4u; ++i) {
			program.block_storage.push_back(std::make_unique<IR::Block>());
			blocks[i]     = program.block_storage.back().get();
			blocks[i]->id = i;
			program.blocks.push_back(blocks[i]);
		}
		blocks[0]->AddBranch(blocks[1]);
		blocks[0]->AddBranch(blocks[2]);
		blocks[1]->AddBranch(blocks[3]);
		blocks[2]->AddBranch(blocks[3]);

		auto& ff = blocks[0]->AppendNewInst(
		    IR::ValueOpcode::GetBuiltin,
		    {IR::Value(static_cast<uint32_t>(IR::StageInputKind::FrontFacing)), IR::Value(0u)});
		auto& cond = blocks[0]->AppendNewInst(
		    IR::ValueOpcode::INotEqual32, {IR::Value(&ff), IR::Value(0u)});
		blocks[0]->condition              = IR::Value(&cond);
		blocks[0]->terminator.kind        = Recompiler::CFG::TerminatorKind::ConditionalBranch;
		blocks[0]->terminator.true_block  = blocks[1];
		blocks[0]->terminator.false_block = blocks[2];
		blocks[0]->terminator.merge_block = blocks[3];

		blocks[1]->terminator.kind       = Recompiler::CFG::TerminatorKind::Branch;
		blocks[1]->terminator.true_block = blocks[3];
		auto& i_val = blocks[1]->AppendNewInst(
		    IR::ValueOpcode::GetBuiltin,
		    {IR::Value(static_cast<uint32_t>(IR::StageInputKind::BaryCoordSmoothCentroid)), IR::Value(0u)});

		blocks[2]->terminator.kind       = Recompiler::CFG::TerminatorKind::Branch;
		blocks[2]->terminator.true_block = blocks[3];
		auto& j_val = blocks[2]->AppendNewInst(
		    IR::ValueOpcode::GetBuiltin,
		    {IR::Value(static_cast<uint32_t>(IR::StageInputKind::BaryCoordSmoothCentroid)), IR::Value(1u)});

		blocks[3]->terminator.kind = Recompiler::CFG::TerminatorKind::Return;
		auto& phi = blocks[3]->AppendNewInst(
		    IR::ValueOpcode::Phi, {}, static_cast<uint64_t>(IR::Type::U32));
		phi.AddPhiOperand(blocks[1], IR::Value(&i_val));
		phi.AddPhiOperand(blocks[2], IR::Value(&j_val));
		auto& out = blocks[3]->AppendNewInst(
		    IR::ValueOpcode::CompositeConstructU32x4,
		    {IR::Value(&phi), IR::Value(0u), IR::Value(0u), IR::Value(0x3f800000u)});
		program.export_info.push_back({IR::ExportTargetKind::Mrt, 0u, 0xfu, false, false});
		blocks[3]->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out), IR::Value(true)},
		                         std::bit_cast<uint64_t>(IR::ExportFlags {.index = 0u}));

		ShaderPixelInputInfo pixel {};
		pixel.wave_size              = 64u;
		pixel.target_shader_mask     = 0xfu;
		pixel.target_output_mode[0]  = 9u;
		pixel.ps_front_face_all_bits = true;
		pixel.target_export_mapping.fill(Prospero::ColorComponentMapping {});

		program.srt_plan_complete          = true;
		program.resource_tracking_complete = true;
		IR::CollectShaderInfo(program, {.pixel = &pixel});
		const Recompiler::Spirv::Profile profile {};
		const auto spirv = Recompiler::Spirv::EmitProgram(program, {.pixel = &pixel},
		                                                  IR::PushData::PixelStart, profile);
		std::string text;
		ValidateAndDisassemble(spirv, "CrossBlockCentroidBary", text);
		const auto cnt = CountSubstring(text, "InterpolateAtCentroid");
		if (cnt != 2u) {
			std::fprintf(stderr, "CrossBlockCentroidBary count=%zu disasm:\n%s\n", cnt, text.c_str());
		}
		Check(cnt == 2u, "expected exactly 2 InterpolateAtCentroid calls across separate blocks");
	}
	{
		IR::Program program;
		program.stage     = ShaderType::Pixel;
		program.wave_size = 64u;
		program.block_storage.push_back(std::make_unique<IR::Block>());
		auto& block = *program.block_storage.back();
		program.blocks.push_back(&block);
		block.terminator.kind = Recompiler::CFG::TerminatorKind::Return;

		auto& ci = block.AppendNewInst(
		    IR::ValueOpcode::GetBuiltin,
		    {IR::Value(static_cast<uint32_t>(IR::StageInputKind::BaryCoordSmoothCentroid)), IR::Value(0u)});
		auto& cj = block.AppendNewInst(
		    IR::ValueOpcode::GetBuiltin,
		    {IR::Value(static_cast<uint32_t>(IR::StageInputKind::BaryCoordSmoothCentroid)), IR::Value(1u)});
		auto& si = block.AppendNewInst(
		    IR::ValueOpcode::GetBuiltin,
		    {IR::Value(static_cast<uint32_t>(IR::StageInputKind::BaryCoordSmoothSample)), IR::Value(0u)});
		auto& sj = block.AppendNewInst(
		    IR::ValueOpcode::GetBuiltin,
		    {IR::Value(static_cast<uint32_t>(IR::StageInputKind::BaryCoordSmoothSample)), IR::Value(1u)});
		auto& out = block.AppendNewInst(
		    IR::ValueOpcode::CompositeConstructU32x4,
		    {IR::Value(&ci), IR::Value(&cj), IR::Value(&si), IR::Value(&sj)});
		program.export_info.push_back({IR::ExportTargetKind::Mrt, 0u, 0xfu, false, false});
		block.AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out), IR::Value(true)},
		                    std::bit_cast<uint64_t>(IR::ExportFlags {.index = 0u}));

		ShaderPixelInputInfo pixel {};
		pixel.wave_size             = 64u;
		pixel.target_shader_mask    = 0xfu;
		pixel.target_output_mode[0] = 9u;
		pixel.target_export_mapping.fill(Prospero::ColorComponentMapping {});

		program.srt_plan_complete          = true;
		program.resource_tracking_complete = true;
		IR::CollectShaderInfo(program, {.pixel = &pixel});
		const Recompiler::Spirv::Profile profile {};
		const auto spirv = Recompiler::Spirv::EmitProgram(program, {.pixel = &pixel},
		                                                  IR::PushData::PixelStart, profile);
		std::string text;
		ValidateAndDisassemble(spirv, "CombinedCentroidAndSampleBary", text);
		const auto centroid_cnt = CountSubstring(text, "InterpolateAtCentroid");
		const auto sample_cnt   = CountSubstring(text, "InterpolateAtSample");
		if (centroid_cnt != 1u || sample_cnt != 1u) {
			std::fprintf(stderr, "CombinedBary centroid=%zu sample=%zu disasm:\n%s\n",
			             centroid_cnt, sample_cnt, text.c_str());
		}
		Check(centroid_cnt == 1u, "expected exactly 1 InterpolateAtCentroid in combined block");
		Check(sample_cnt == 1u, "expected exactly 1 InterpolateAtSample in combined block");
	}
}

void TestObjectPrimitiveIdEndProgramOnly() {
	constexpr std::array<uint32_t, 1> EndProgram {0xbf810000u};
	ShaderPixelInputInfo pixel {};
	pixel.object_primitive_id = true;
	Recompiler::CompileOptions options {};
	options.stage            = ShaderType::Pixel;
	options.wave_size        = pixel.wave_size;
	options.shader_hash      = 0x28990001ull;
	options.input_info.pixel = &pixel;
	const auto source     = Recompiler::PrepareShaderSource(EndProgram, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const IR::ResourceSpecialization specialization;
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
	std::string text;
	ValidateAndDisassemble(compiled.spirv, "ObjectPrimitiveIdEndProgramOnly", text);
	Check(text.find("BuiltIn PrimitiveId") != std::string::npos,
	      "END_PROGRAM object_primitive_id missing BuiltIn PrimitiveId");
	Check(text.find("Location 7") != std::string::npos,
	      "END_PROGRAM object_primitive_id missing Location 7 output");
	const auto loc_pos = text.find(" Location 7");
	std::string loc_var;
	if (loc_pos != std::string::npos) {
		const auto line_start = text.rfind('\n', loc_pos);
		const auto prefix     = std::string("OpDecorate ");
		const auto var_start  = text.find(prefix, line_start == std::string::npos ? 0u : line_start + 1u);
		if (var_start != std::string::npos && var_start < loc_pos) {
			loc_var = text.substr(var_start + prefix.size(), loc_pos - (var_start + prefix.size()));
		}
	}
	Check(!loc_var.empty() && text.find("OpStore " + loc_var + " ") != std::string::npos,
	      "END_PROGRAM object_primitive_id missing OpStore to Location 7 output");
	Check(text.find("OpKill") == std::string::npos &&
	          text.find("OpDemoteToHelperInvocation") == std::string::npos,
	      "END_PROGRAM object_primitive_id unexpectedly emitted kill/demote");
}

void TestDegenerateConditionalBranchLowersToBranch() {
	IR::Program program;
	program.stage     = ShaderType::Pixel;
	program.wave_size = 64u;
	std::array<IR::Block*, 2> blocks {};
	for (uint32_t i = 0; i < 2u; ++i) {
		program.block_storage.push_back(std::make_unique<IR::Block>());
		blocks[i]     = program.block_storage.back().get();
		blocks[i]->id = i;
		program.blocks.push_back(blocks[i]);
	}
	blocks[0]->AddBranch(blocks[1]);
	auto& ff = blocks[0]->AppendNewInst(
	    IR::ValueOpcode::GetBuiltin,
	    {IR::Value(static_cast<uint32_t>(IR::StageInputKind::FrontFacing)), IR::Value(0u)});
	auto& cond = blocks[0]->AppendNewInst(
	    IR::ValueOpcode::INotEqual32, {IR::Value(&ff), IR::Value(0u)});
	blocks[0]->condition              = IR::Value(&cond);
	blocks[0]->terminator.kind        = Recompiler::CFG::TerminatorKind::ConditionalBranch;
	blocks[0]->terminator.true_block  = blocks[1];
	blocks[0]->terminator.false_block = blocks[1];
	blocks[0]->terminator.merge_block = blocks[1];

	blocks[1]->terminator.kind = Recompiler::CFG::TerminatorKind::Return;
	auto& out = blocks[1]->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(0x3f800000u), IR::Value(0u), IR::Value(0u), IR::Value(0x3f800000u)});
	program.export_info.push_back({IR::ExportTargetKind::Mrt, 0u, 0xfu, false, false});
	blocks[1]->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out), IR::Value(true)},
	                         std::bit_cast<uint64_t>(IR::ExportFlags {.index = 0u}));

	ShaderPixelInputInfo pixel {};
	pixel.wave_size              = 64u;
	pixel.target_shader_mask     = 0xfu;
	pixel.target_output_mode[0]  = 9u;
	pixel.ps_front_face_all_bits = true;
	pixel.target_export_mapping.fill(Prospero::ColorComponentMapping {});
	program.srt_plan_complete          = true;
	program.resource_tracking_complete = true;
	IR::CollectShaderInfo(program, {.pixel = &pixel});
	const Recompiler::Spirv::Profile profile {};
	const auto spirv = Recompiler::Spirv::EmitProgram(program, {.pixel = &pixel},
	                                                  IR::PushData::PixelStart, profile);
	std::string text;
	ValidateAndDisassemble(spirv, "DegenerateConditionalBranch", text);
	Check(text.find("OpBranchConditional") == std::string::npos,
	      "identical-target conditional branch emitted OpBranchConditional");
	Check(text.find("OpSelectionMerge") == std::string::npos,
	      "identical-target conditional branch emitted OpSelectionMerge");
	Check(text.find("OpBranch ") != std::string::npos,
	      "identical-target conditional branch missing OpBranch");
}

}

int main() {
	TestVertexPositionInvariant();
	TestMeshPositionInvariant();
	TestPerVertexInterpolationUsesVertexDeltas();
	TestConstantTessellationIndices();
	TestSharedBarycentricInterpolation();
	TestCrossBlockAndCombinedBarycentricInterpolation();
	TestObjectPrimitiveIdEndProgramOnly();
	TestDegenerateConditionalBranchLowersToBranch();
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %u checks failed\n", Name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
