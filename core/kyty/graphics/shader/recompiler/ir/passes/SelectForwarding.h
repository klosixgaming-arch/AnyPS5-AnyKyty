#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler::IR {

uint32_t ForwardGuardedSelects(const BlockList& blocks);

}
