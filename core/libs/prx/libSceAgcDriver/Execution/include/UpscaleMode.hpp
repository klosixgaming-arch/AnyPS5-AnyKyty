#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_UPSCALEMODE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_UPSCALEMODE_HPP

#include "DecimalFloat.hpp"
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace AgcDriver {

struct UpscaleMode {
    bool fsr = false;
    bool cmaa2 = false;
    bool rcas = false;
    float sharpness = 0.2f;
};

inline UpscaleMode SelectUpscaleMode(const char* upscale, const char* sharpness) {
    UpscaleMode mode;
    if (upscale != nullptr && *upscale != '\0') {
        const std::string_view text(upscale);
        if (text == "fsr") {
            mode.fsr = true;
        } else if (text == "cmaa2") {
            mode.cmaa2 = true;
        } else if (text == "rcas") {
            mode.rcas = true;
        } else {
            throw std::runtime_error("Vulkan presentation: ANYPS5_UPSCALE must be fsr, cmaa2, rcas or unset");
        }
    }
    if (sharpness != nullptr && *sharpness != '\0') {
        float value = 0.0f;
        const auto error = DecimalFloat::ParseTerminated(sharpness, value);
        if (error != std::errc{} || !std::isfinite(value) || value < 0.0f || value > 2.0f) {
            throw std::runtime_error("Vulkan presentation: ANYPS5_FSR_SHARPNESS must be a number from 0.0 to 2.0");
        }
        mode.sharpness = value;
    }
    return mode;
}

}

#endif
