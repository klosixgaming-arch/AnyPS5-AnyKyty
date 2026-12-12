# kyty

## add Functional

- [Line-strip mesh input](../../../core/kyty/graphics/shader/shader.h) (Kyty) - `Prospero::PrimitiveType::kLineStrip` (value `3`) sizes mesh entry as two vertices with a one-vertex step, matching AGC assembly, so wave64 line-strip mesh groups with one more vertex than primitives (for example `63` primitives and `64` vertices) are accepted cleanly in `PrepareMeshProgram` and `TranslateProgram`. Console line-strip primitive restart under GS/mesh shaders is not measured.
