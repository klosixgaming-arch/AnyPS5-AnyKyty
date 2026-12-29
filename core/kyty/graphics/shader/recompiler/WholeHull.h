#pragma once

#include "graphics/shader/shader.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace Libs::Graphics::ShaderRecompiler {

[[nodiscard]] bool IsWholeHullProgram(std::span<const uint32_t> code, ShaderType stage);
[[nodiscard]] uint8_t WholeHullSplitMask(std::span<const uint32_t> code);
[[nodiscard]] std::optional<Decoder::Program> TryDecodeHullPart(std::span<const uint32_t> code,
                                                                ShaderType stage,
                                                                uint32_t wave_size,
                                                                bool same_points,
                                                                std::string* refusal = nullptr);
[[nodiscard]] Decoder::Program DecodeHullPart(std::span<const uint32_t> code, ShaderType stage,
                                              uint32_t wave_size, bool same_points);

}
