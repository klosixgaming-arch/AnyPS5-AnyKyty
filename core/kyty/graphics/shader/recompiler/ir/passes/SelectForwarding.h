#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler::IR {

struct Program;

uint32_t ForwardGuardedSelects(const BlockList& blocks);
uint32_t ForwardGuardedSelects(Program& program, bool allow_wqm_quad = true);

}
