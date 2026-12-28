#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include "SceShaders.hpp"
#include "prx/libSceAgcDriver/KytyShim/src/EntryApi.hpp"
#include "prx/libSceAgcDriver/KytyShim/src/Replay.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#if !defined(ANYPS5_KYTY_DLL)
#include "prx/libSceAgcDriver/Execution/include/FrameRecorder.hpp"
#endif
#include "prx/libSceAgcDriver/Execution/include/ShaderPreparationScope.hpp"

#include "graphics/shader/shader.h"

namespace {

namespace Kyty = Libs::Graphics;

static_assert(sizeof(Shader) == sizeof(Kyty::Shader));
static_assert(offsetof(Shader, user_data) == offsetof(Kyty::Shader, user_data));
static_assert(offsetof(Shader, code) == offsetof(Kyty::Shader, code));
static_assert(offsetof(Shader, cx_registers) == offsetof(Kyty::Shader, cx_registers));
static_assert(offsetof(Shader, sh_registers) == offsetof(Kyty::Shader, sh_registers));
static_assert(offsetof(Shader, specials) == offsetof(Kyty::Shader, specials));
static_assert(offsetof(Shader, input_semantics) == offsetof(Kyty::Shader, input_semantics));
static_assert(offsetof(Shader, shader_size) == offsetof(Kyty::Shader, shader_size));
static_assert(offsetof(Shader, num_input_semantics) == offsetof(Kyty::Shader, num_input_semantics));
static_assert(offsetof(Shader, scratch_size_dw_per_thread) == offsetof(Kyty::Shader, scratch_size_dw_per_thread));
static_assert(offsetof(Shader, special_sizes_bytes) == offsetof(Kyty::Shader, special_sizes_bytes));
static_assert(offsetof(Shader, type) == offsetof(Kyty::Shader, type));
static_assert(offsetof(Shader, num_cx_registers) == offsetof(Kyty::Shader, num_cx_registers));
static_assert(offsetof(Shader, num_sh_registers) == offsetof(Kyty::Shader, num_sh_registers));
static_assert(sizeof(ShaderRegister) == sizeof(Kyty::ShaderRegister));
static_assert(sizeof(ShaderSpecialRegs) == sizeof(Kyty::ShaderSpecialRegs));
static_assert(offsetof(ShaderSpecialRegs, vgt_shader_stages_en) == offsetof(Kyty::ShaderSpecialRegs, vgt_shader_stages_en));
static_assert(offsetof(ShaderSpecialRegs, dispatch_modifier) == offsetof(Kyty::ShaderSpecialRegs, dispatch_modifier));
static_assert(sizeof(ShaderUserData) == sizeof(Kyty::ShaderUserData));
static_assert(offsetof(ShaderUserData, direct_resource_offset) == offsetof(Kyty::ShaderUserData, direct_resource_offset));
static_assert(offsetof(ShaderUserData, sharp_resource_offset) == offsetof(Kyty::ShaderUserData, sharp_resource_offset));
static_assert(offsetof(ShaderUserData, eud_size_dw) == offsetof(Kyty::ShaderUserData, eud_size_dw));
static_assert(offsetof(ShaderUserData, srt_size_dw) == offsetof(Kyty::ShaderUserData, srt_size_dw));
static_assert(offsetof(ShaderUserData, direct_resource_count) == offsetof(Kyty::ShaderUserData, direct_resource_count));
static_assert(offsetof(ShaderUserData, sharp_resource_count) == offsetof(Kyty::ShaderUserData, sharp_resource_count));
static_assert(sizeof(ShaderSemantic) == sizeof(Kyty::ShaderSemantic));
static_assert(sizeof(ShaderSharp) == sizeof(Kyty::ShaderSharp));

void ExtractRegistrationInfo(const Shader* shader, bool replay, Kyty::ShaderRegistrationInfo& out) {
    constexpr std::uint32_t MaxUserSgprs = 32u;
    const auto type = static_cast<Kyty::Prospero::ShaderBinaryType>(shader->type);
    if (type == Kyty::Prospero::ShaderBinaryType::kCs) {
        if (shader->sh_registers == nullptr || shader->num_sh_registers == 0u) return;
        const std::size_t count = shader->num_sh_registers;
        if (replay) KytyShim::Entry::CheckGuestRange(shader->sh_registers, count * sizeof(ShaderRegister), alignof(ShaderRegister));
        bool has_x = false, has_y = false, has_z = false, has_rsrc1 = false, has_rsrc2 = false;
        std::uint32_t gx = 0u, gy = 0u, gz = 0u, rsrc1 = 0u, rsrc2 = 0u;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& reg = shader->sh_registers[i];
            switch (reg.offset) {
                case 0x207u: gx = reg.value; has_x = true; break;
                case 0x208u: gy = reg.value; has_y = true; break;
                case 0x209u: gz = reg.value; has_z = true; break;
                case 0x212u: rsrc1 = reg.value; has_rsrc1 = true; break;
                case 0x213u: rsrc2 = reg.value; has_rsrc2 = true; break;
                default: break;
            }
        }
        if (!has_x || !has_y || !has_z || !has_rsrc1 || !has_rsrc2) return;
        if (gx == 0u || gy == 0u || gz == 0u || static_cast<std::uint64_t>(gx) * gy > 1024u ||
            static_cast<std::uint64_t>(gx) * gy * gz > 1024u) {
            return;
        }
        const std::uint32_t user_sgpr = (rsrc2 >> 1u) & 0x1fu;
        if (user_sgpr > MaxUserSgprs) return;
        std::uint32_t modifier = 0u;
        constexpr std::size_t Needed = offsetof(ShaderSpecialRegs, dispatch_modifier) + sizeof(std::uint32_t);
        if (shader->specials != nullptr && (shader->special_sizes_bytes == 0u || shader->special_sizes_bytes >= Needed)) {
            if (replay) KytyShim::Entry::CheckGuestRange(shader->specials, Needed, alignof(ShaderSpecialRegs));
            modifier = shader->specials->dispatch_modifier;
        }
        out.has_compute        = true;
        out.compute.threads[0] = gx;
        out.compute.threads[1] = gy;
        out.compute.threads[2] = gz;
        out.compute.rsrc1      = rsrc1;
        out.compute.rsrc2      = rsrc2;
        out.compute.modifier   = modifier;
        out.compute.scratch    = shader->scratch_size_dw_per_thread;
        return;
    }
    if (type == Kyty::Prospero::ShaderBinaryType::kGs) {
        if (shader->sh_registers == nullptr || shader->num_sh_registers == 0u) return;
        const std::size_t sh_count = shader->num_sh_registers;
        if (replay) KytyShim::Entry::CheckGuestRange(shader->sh_registers, sh_count * sizeof(ShaderRegister), alignof(ShaderRegister));
        bool has_rsrc2 = false;
        std::uint32_t rsrc2 = 0u;
        for (std::size_t i = 0; i < sh_count; ++i) {
            if (shader->sh_registers[i].offset == 0x8bu) {
                rsrc2 = shader->sh_registers[i].value;
                has_rsrc2 = true;
                break;
            }
        }
        if (!has_rsrc2) return;
        const std::uint32_t user_sgpr = ((rsrc2 >> 1u) & 0x1fu) + (((rsrc2 >> 27u) & 0x1u) << 5u);
        const std::uint32_t lds_size = (rsrc2 >> 19u) & 0xffu;
        if (user_sgpr > MaxUserSgprs || lds_size != 0u) return;
        std::uint32_t stages_en = 0u;
        constexpr std::size_t Needed = offsetof(ShaderSpecialRegs, vgt_shader_stages_en) + sizeof(ShaderRegister);
        if (shader->specials != nullptr && (shader->special_sizes_bytes == 0u || shader->special_sizes_bytes >= Needed)) {
            if (replay) KytyShim::Entry::CheckGuestRange(shader->specials, Needed, alignof(ShaderSpecialRegs));
            stages_en = shader->specials->vgt_shader_stages_en.value;
        }
        if ((stages_en & 0x24u) != 0u) return;
        std::uint32_t pa_cl_vs_out_cntl = 0u;
        if (shader->cx_registers != nullptr && shader->num_cx_registers != 0u) {
            const std::size_t cx_count = shader->num_cx_registers;
            if (replay) KytyShim::Entry::CheckGuestRange(shader->cx_registers, cx_count * sizeof(ShaderRegister), alignof(ShaderRegister));
            for (std::size_t i = 0; i < cx_count; ++i) {
                if (shader->cx_registers[i].offset == 0x207u) {
                    pa_cl_vs_out_cntl = shader->cx_registers[i].value;
                    break;
                }
            }
        }
        out.has_vertex                 = true;
        out.vertex.user_sgpr           = user_sgpr;
        out.vertex.lds_size_dwords     = 0u;
        out.vertex.wave_size           = (stages_en & 0x00400000u) != 0u ? 32u : 64u;
        out.vertex.scratch_size_dwords = shader->scratch_size_dw_per_thread;
        out.vertex.pa_cl_vs_out_cntl   = pa_cl_vs_out_cntl;
    }
}

struct ShaderMap {
    ShaderMap() { Kyty::ShaderInit(); }
};

const ShaderMap shaderMap;

}

extern "C" void AgcDriverRegisterShader_nid_postfix(const Shader* shader) {
    const bool replay = KytyShim::Replay::Replaying();
    if (replay) KytyShim::Entry::CheckGuestRange(shader, sizeof(Shader), alignof(Shader));
    if (shader->code == nullptr || shader->shader_size == 0 || shader->shader_size % sizeof(std::uint32_t) != 0) {
        char text[160];
        std::snprintf(text, sizeof(text), "kyty GPU backend: shader header 0x%llx has no code (code 0x%llx, %u bytes)", static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(shader)),
                      static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(shader->code)), static_cast<unsigned>(shader->shader_size));
        throw std::runtime_error(text);
    }
    if (replay) KytyShim::Entry::CheckGuestRange(const_cast<const void*>(shader->code), shader->shader_size, sizeof(std::uint32_t));
    Kyty::ShaderMappedData map;
    map.type = static_cast<Kyty::Prospero::ShaderBinaryType>(shader->type);
    map.user_data = reinterpret_cast<Kyty::ShaderUserData*>(shader->user_data);
    map.input_semantics = reinterpret_cast<Kyty::ShaderSemantic*>(shader->input_semantics);
    map.num_input_semantics = shader->num_input_semantics;
    map.code_size_bytes = shader->shader_size;
    map.scratch_size_dwords = shader->scratch_size_dw_per_thread;
    ExtractRegistrationInfo(shader, replay, map.registration);
    const auto accept = [&] { Kyty::ShaderMapUserData(reinterpret_cast<std::uint64_t>(shader->code), map); };
#if !defined(ANYPS5_KYTY_DLL)
    if (auto* recorder = AgcDriver::FrameRecorder::Active()) {
        recorder->RegisterShader(shader, accept);
        return;
    }
#endif
    accept();
}

#if defined(ANYPS5_KYTY_DLL)
extern "C" void AgcDriverResolveShaderAbi_nid_postfix(const Shader*, std::span<const ShaderRegister>, std::span<const ShaderRegister>) {}

extern "C" void AgcDriverResolveGraphicsStagesAbi_nid_postfix(std::span<const Shader* const>, std::span<const ShaderRegister>, std::span<const ShaderRegister>) {}

extern "C" void AgcDriverResolveGraphicsAbi_nid_postfix(const Shader*, const Shader*, std::uint32_t) {}
#else
extern "C" void AgcDriverResolveShaderAbi_nid_postfix(const Shader* shader, std::span<const ShaderRegister> context, std::span<const ShaderRegister> primitive) {
    if (auto* recorder = AgcDriver::FrameRecorder::Active()) recorder->ResolveShaderAbi(shader, context, primitive);
}

extern "C" void AgcDriverResolveGraphicsStagesAbi_nid_postfix(std::span<const Shader* const> stages, std::span<const ShaderRegister> context, std::span<const ShaderRegister> primitive) {
    if (auto* recorder = AgcDriver::FrameRecorder::Active()) recorder->ResolveGraphicsStagesAbi(stages, context, primitive);
}

extern "C" void AgcDriverResolveGraphicsAbi_nid_postfix(const Shader* vertex, const Shader* pixel, std::uint32_t primitiveType) {
    if (auto* recorder = AgcDriver::FrameRecorder::Active()) recorder->ResolveGraphicsAbi(vertex, pixel, primitiveType);
}
#endif

extern "C" AgcDriver::DriverDetail::ShaderPreparationTransaction* AgcDriverBeginShaderPreparation_nid_postfix(const Shader* const*, std::size_t) {
    return nullptr;
}

extern "C" void AgcDriverCommitShaderPreparation_nid_postfix(AgcDriver::DriverDetail::ShaderPreparationTransaction*) {}

extern "C" void AgcDriverEndShaderPreparation_nid_postfix(AgcDriver::DriverDetail::ShaderPreparationTransaction*) noexcept {}
