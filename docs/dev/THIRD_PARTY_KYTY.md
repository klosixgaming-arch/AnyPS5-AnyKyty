# Kyty code in AnyPS5

`core/kyty/` and `core/libs/prx/libSceAgcDriver/KytyShim/include/` hold the Kyty core. `core/kyty` is maintained in this repository; it derives from [KytyPS5](https://github.com/KytyPS5/KytyPS5) (GPL-2.0).
It is the GPU driver of AnyKyty, the only one: the historical AnyPS5 driver (the `Execution/` and `Graphics/` folders of
`libSceAgcDriver`) and its shader recompiler (`core/shader`) were removed, and the build takes no GPU driver option.

## Licence

The Kyty core is distributed under the GNU General Public License version 2, copied in
[core/kyty/LICENSE](../../core/kyty/LICENSE). The original Kyty code by InoriRus was published under the MIT licence, copied
in [core/kyty/LICENSES/Kyty-MIT.txt](../../core/kyty/LICENSES/Kyty-MIT.txt). Two files carry a notice of their own, kept
verbatim at their top:

| File | Notice |
|---|---|
| `core/kyty/common/alignment.h` | 2014 Jannik Vogel, CC0-1.0 |
| `core/kyty/graphics/host_gpu/shaders/fault_buffer_process.comp` | 2024 shadPS4 Emulator Project, GPL-2.0-or-later |

## Folders

| AnyPS5 path | Path in the imported tree | Files |
|---|---|---|
| `core/kyty/graphics/` | `src/graphics/` | every file |
| `core/kyty/common/` | `src/common/` | every file except `CMakeLists.txt` |
| `core/kyty/cmake/` | `src/` | `embed_spirv.cmake`, `cmake_config.h.in`, `kytyGitVersion.h.in` |
| `core/libs/prx/libSceAgcDriver/KytyShim/include/kernel/` | `src/kernel/` | `eventQueue.h`, `fileSystem.h`, `memory.h`, `pthread.h` |
| `core/libs/prx/libSceAgcDriver/KytyShim/include/libs/` | `src/libs/` | `agc.h`, `controller.h`, `errno.h`, `hmd2.h`, `libs.h` |
| `core/libs/prx/libSceAgcDriver/KytyShim/include/loader/` | `src/loader/` | `demonsSoulsPageFree.h`, `demonsSoulsTitle.h`, `guestOodle.h`, `systemContent.h`, `timer.h` |

Outside those folders, code adapted from the Kyty core is built into AnyKyty as well:

| AnyPS5 path | Path in the imported tree | What |
|---|---|---|
| `core/libs/prx/libSceAgc/Kyty/` | `src/libs/agc.cpp` | `AgcGetFusedShaderSize`, `AgcFuseShaderHalves_0200`, `AgcFuseShaderHalves`, `AgcCreatePrimState`, `AgcUpdatePrimState`, `AgcGetGsOversubscription`, `AgcCreateInterpolantMapping`, `AgcCreateInterpolantMapping2`, `AgcGetRegisterDefaults2`, `AgcGetRegisterDefaults2Internal`, as AnyPS5's `sceAgc…` exports of the same NIDs; a missing register throws instead of dereferencing null |

The headers under `KytyShim/include/` are the contract of the shim: they are the declarations of the KytyPS5 kernel,
library and loader functions that `graphics/` and `common/` call, and the shim implements them on top of AnyPS5.
`libs/dialog.h` is left out: no source of `kyty_gpu` includes it, and its `ErrorDialogOpen` and `ErrorDialogClose` would
be second declarations of AnyPS5 exports for `core/libs/tests/test_public_headers.py`, which reads every header under
`core/` without namespaces.

`core/kyty/cmake/PatchSpirvTools.cmake` is not from KytyPS5: it is AnyPS5's patch of the bundled SPIRV-Tools, which `core/kyty/CMakeLists.txt` includes, moved here from the removed `core/shader/recompiler`.

## Changes from the import

- Every comment is removed, except the two notices above. `core/kyty/tools/kyty_import.py` does it with a C++ lexer
  that keeps string, character and raw string literals and digit separators intact, and checks each file: the token
  stream that `g++ -fpreprocessed` produces is the same before and after, preprocessor line ends included.
- Fixes made in [KytyPS5](https://github.com/KytyPS5/KytyPS5) after the imported revision, merged on its `main` or open as pull
  requests, are applied on top of it, stripped of comments the same way, one commit each with a
  `Ported-from: KytyPS5 <commit>` line per upstream commit:

  | KytyPS5 commit | Pull request | Change |
  |---|---|---|
  | `174ec912` | — | `V_MSAD_U8` is translated |
  | `2f26870e` | — | the device enables `VK_KHR_compute_shader_derivatives`, whose capabilities the translator emits |
  | `a2ea94e9` | — | no swapchain is created while the window's surface has no area |
  | `50c0c066`, `18809cb0`, `15c8c618` | — | the VideoOut output transfer applies to linear formats, unpremultiplied PQ overlays are clamped, the HDR attribute check is part of the `ATTRIBUTE` default; `50c0c066` adapted to the imported revision |
  | `2086171a` | — | `pm4Handlers.cpp` only: a flip block on an async compute queue (`R = 0`) is recognised |
  | `85e775f0` | #2062 | `RenderContext` builds the image heap before the pipeline cache |
  | `8d2e4376` | #2245 | `LOAD_*_REG_INDEX` honour their `data_format` field |
  | `bd2cffb2` | #2363 | write-only R16G16 signed storage images go through their unsigned view |
  | `3e2e67c9`, `44016a0a` | #2006 | block-compressed textures get no DCC metadata, in `DeriveTextureDesc` |
  | `d8fcae8e` | #1963 | `BASE_ARRAY` is ignored for 1D and 2D non-array views |
  | `bc553dca` | #1733 | depth-compare samples get a sampler variant of their own |
  | `222d8301` | #1405 | a lone last dword of a command buffer is consumed |
  | `7ee598b4`, `f26b1d7e` | #1403 | a compute dispatch's scalar reads may overlap the start of its own sentinel write range (`FindBuffers`); `a9d34f70`'s `CommitBindings` check is not in the imported revision |
  | `d6ad3c2b` | #1802 | a buffer allocation refused by VMA's budget is retried once without the budget limit |
  | `fc705b4b` | — | `DmaData` no longer drops writes whose destination's low 32 bits are `0x3022c` |
  | `f216821b` | — | an `INDIRECT_BUFFER` target's two low bits are cleared before its commands are fetched |
  | `4cfdc862` | — | `FindImage` keeps a view's mip and layer across later overlap candidates |
  | `f130c02b` | — | `WRITE_DATA` to the GDS destination writes the GDS buffer; adapted to the deferred `WriteData` (one GPU-ordered callback) |
  | `046bf882` | — | the presenter copies only layer 0 of a flipped surface's cached image |
  | `8d0ebb8f` | — | the SRT walker evaluates `SMin32` |
  | `46213dfd` | — | shorter compiled SRT walkers (biased scratch register, bases formed once per walk, folded constant offsets, inline tests of values already evaluated, plain marks of later blocks); ported by hand onto the walker's page cache, flat words and ahead loads, kept after an in-run A/B (+4.0 % on Ghost of Yotei) |
  | `f6e3373d` | #2407 | `AssociateStencil` tells the image heap before it rewrites an image as a stencil plane |
  | `c453fc68`, `073d6937` | #1622 | an f32 add or subtract of a `V_MUL_F32` product, directly, negated, or through a bitcast or the EXEC select of a VGPR write, is `NoContraction`; behind `KYTY_F32_PRODUCT_NO_CONTRACTION` until its cost is measured |

  `Presenter::PrepareFrame` takes the VideoOut pixel format since `50c0c066`: the shim passes the display buffer's
  `pixelFormat`.
- Nothing else is changed in the imported files. Adaptations to AnyPS5 go in the shim, or under
  `#if defined(ANYPS5_KYTY)` in `core/kyty/`. `ANYPS5_KYTY=1` is defined for every target.
- `graphics/` calls four functions of SDL3 (`SDL_LoadObject`, `SDL_LoadFunction`, `SDL_UnloadObject` to open the
  DLSS and FSR libraries when the user supplies them, `SDL_GetBasePath` to find shipped pipeline manifests). AnyPS5 has
  SDL2, so `core/libs/prx/libSceAgcDriver/KytyShim/compat/SDL3/` gives `kyty_gpu` these four over `dlopen` and
  `/proc/self/exe`; nothing else of SDL3 is declared there.
- `pipelineManifest.cpp` calls `stbi_zlib_decode_buffer`, whose implementation upstream compiles in
  `src/libs/libJpegDec.cpp`, which is not imported; AnyPS5 compiles `stb_image` as `static` in its own decoders, so
  `kyty_gpu` compiles one `STB_IMAGE_IMPLEMENTATION` unit of its own (generated `stb_image.c`).

## Build

The Kyty core builds with Clang only (GCC rejects its Vulkan-Hpp aggregate assignments and `__builtin_memcpy_inline`).
`core/kyty/CMakeLists.txt` is therefore a project of its own, which `core/kyty/cmake/KytyBackend.cmake` builds with
`clang` and `clang++` as the external project `kyty_gpu` in every full build; the rest of AnyPS5 stays
on GCC. Clang is given `--gcc-install-dir` of the GCC that builds AnyPS5, so both sides use the same libstdc++ headers.
The sub-build uses upstream's compiler options (`-march=x86-64-v3 -ffp-contract=off -fno-rtti -fno-exceptions -g`,
`-fexceptions` for `common/`, `descriptors.cpp` and `pipelineCache.cpp`), Tracy on demand, and its own SPIRV-Tools and
glslang (with the optimizer, for `glslangValidator -Os` on upstream's utility shaders). `Kyty::gpu` is the interface
target that links the resulting archives into AnyPS5. `kyty_gpu` builds every source under `graphics/` and `common/`:
the imported sources it had no use for (the window, input, overlays, OpenXR, RenderDoc, trophies, localization and the
upstream log) are not in the tree. `core/kyty/tools/kyty_frontier.py` lists the symbols `kyty_gpu` still needs from the
shim.
`kyty_gpu` is compiled with the profile of `core/kyty/pgo/` by default ([profile-guided optimization](KYTY_PGO.md)).

### Windows

On Windows AnyPS5 is built with MinGW-w64 GCC and `kyty_gpu` with the `clang` and `clang++` of an LLVM release found on
`PATH`, for the `x86_64-w64-windows-gnu` target, with `--sysroot` set to the MinGW-w64 installation of that GCC
(`ANYPS5_KYTY_SYSROOT`). Three options make its objects link with GCC's: `-femulated-tls` (GCC's thread-local storage
model on MinGW, which libstdc++ uses), `-fno-zero-initialized-in-bss` (GCC puts every inline variable in a `.data$`
section, and GNU ld only merges sections of one name) and `-mno-red-zone`. The shim is compiled with
`-fno-extern-tls-init`, and `MemoryTracker::s_deferred` is declared without `inline` for GCC there, because GCC on
MinGW emits the initialisation function of an inline `thread_local` variable once per translation unit. ThinLTO is off:
lld cannot pre-link COFF objects with `-r`.

The second view of guest memory (`DirectMemoryEnableView`) is a reserved range. Anonymous guest memory in the arena is
mapped from pagefile-backed sections of 1 GiB, each created and mapped into the view when memory is first committed in
its range, and each direct memory backing is mapped at its physical offset after the guest range. A section page cannot
be given back to the system, so a page that held data is zeroed when it is unmapped and stays committed. Access
violations reach `KytyShim::HandleHostFault` from libc's vectored exception handler through
`GuestArenaSetGpuFaultHandler`. KytyPS5's pipeline helper processes are not imported: a helper is the executable started
again with `--pipeline-helper`, and here the executable is the converted title.

## Third-party code

The dependencies of `graphics/` and `common/` that AnyPS5 did not have are submodules at the revisions the imported
tree pinned:

| Submodule | Revision | Licence |
|---|---|---|
| `3rdparty/fmt` | `11ddbcb7898d2d3445d431a54814367b21dee6ad` | MIT-style ({fmt} licence) |
| `3rdparty/xxHash` | `e573d4d2aaeaba0f3e5a0a9a54144a1f2b4b56e7` | BSD-2-Clause |
| `3rdparty/magic_enum` | `1384769c66bd16ec9bb1353f45fe8ec8ccc12dbd` (v0.9.8) | MIT |
| `3rdparty/xbyak` | `44a72f369268f7d552650891b296693e91db86bb` | BSD-3-Clause |
| `3rdparty/zydis` | `120e0e705f8e3b507dc49377ac2879979f0d545c` (with `dependencies/zycore`) | MIT |

`3rdparty/ffx-api` holds the four AMD FidelityFX API headers the imported tree vendored in `3rdparty/ffx-api`
(FidelityFX-SDK v2.4.0, `Kits/FidelityFX`, unmodified, MIT licence in `3rdparty/ffx-api/LICENSE.txt`); `fsr.cpp` only
declares the API with them and loads AMD's libraries at run time.

`zydis` is used by the KytyPS5 loader (`x64InstructionEmulator.cpp`, `guestInstructionPatcher.cpp`), not by
`graphics/` or `common/`: `kyty_gpu` does not build it. Vulkan-Headers, VulkanMemoryAllocator, SPIRV-Headers,
SPIRV-Tools, glslang, tracy, stb, zstd and ZArchive are AnyPS5's own submodules, built a second time by the Clang
sub-build.

## Import tool

`core/kyty/tools/kyty_import.py` is historical: it made the first import of the folders above from a Kyty source tree,
without comments, and reported any file whose tokens changed. `core/kyty` is maintained in this repository; fixes taken
from [KytyPS5](https://github.com/KytyPS5/KytyPS5) carry a `Ported-from: KytyPS5 <commit>` line.

## Settings of the kyty build

A build reads its settings from environment variables, once per process. The tables below list every `KYTY_*` name the code under `core/` reads, one row each, and `tools/check_kyty_settings.py` fails when a name read in `core/` has no row here or a row names something the code no longer reads. The same names make up the list in `core/libs/prx/libSceAgcDriver/KytyShim/src/Settings.cpp`, and the check also fails when that list and the names read in `core/` differ. At start, after the host report, a session prints `[kyty] <name> is set but not read by this build` once for each other `KYTY_*` variable set in its environment, a removed switch or a misspelt name for example. Three kinds of reader exist:

- `KytyShim::StartRuntime()` (`core/libs/prx/libSceAgcDriver/KytyShim/src/Config.cpp`) loads KytyPS5's `ConfigOptions` at their defaults, then reads the variables named after KytyPS5's command-line options. An empty value counts as unset; an invalid value stops the emulator with a message naming the variable. Rows of this kind say "stops" in their values.
- Code of `core/kyty/`, imported or ours, reads `KYTY_*` names with `std::getenv` or with a small helper that takes the name as a string literal. Each is read once; most accept anything and fall back to the default, as their values column says.
- `common/emulatorConfig.cpp` reads the thread and pipeline variables itself.

A name built at run time from pieces is not supported, because nothing can find it: pass the whole name as a literal.

How to read the columns:

- **Default** is what the code does with the variable unset, in this build; where it differs from the imported Kyty core the effect says so.
- **Category**: `perf` is a performance switch (the default says whether it is on), `compat` fixes or works around wrong output, `option` is a plain user option, `debug` is for debugging and measurement, `experimental` is unfinished, unproven or known to hurt, `inert` has no effect in this build because the code that reads it is not built or never runs.
- **Platform** is `all` unless a part of the effect exists on one system only; `—` for `inert`.
- **Origin** is `Kyty import` for what the import of the Kyty core brought with its name, `Kyty option` for a field of KytyPS5's `ConfigOptions` that `8a29429250` made readable from the environment, and an AnyKyty commit for what this fork added or changed.

### Window, display and upscaling

AnyPS5 opens the window, so Kyty's window options do nothing; `ANYPS5_FULLSCREEN`, `ANYPS5_DISPLAY_INDEX` and the others in [the AnyPS5 settings below](#anyps5-settings-that-an-anykyty-session-also-reads) apply. This build does not read KytyPS5's `KYTY_FULLSCREEN`, `KYTY_HIDE_CURSOR`, `KYTY_VR`, `KYTY_RENDERDOC`, `KYTY_SCREEN_WIDTH`, `KYTY_SCREEN_HEIGHT`, `KYTY_CONSOLE_LANGUAGE`, `KYTY_TROPHY_NOTIFICATIONS` or `KYTY_TROPHY_DURATION`: the code they drive is not built, and the initial window size gives way to AnyPS5's window before any swapchain exists, so setting one changes nothing. KytyPS5's `KYTY_GPU`, an index into the list of Vulkan devices, is not read either: `ANYPS5_GPU` picks the device by a part of its name, as in AnyPS5's own driver.

| Variable | Values | Default | Effect | Category | Platform | Origin |
|---|---|---|---|---|---|---|
| `KYTY_HDR` | `0` or `1`, else stops | `0` | Asks for an HDR10 swapchain format; without one the log says `HDR10 surface unavailable; using SDR output` | option | all | Kyty option |
| `KYTY_STRETCH` | `0` or `1`, else stops | `0` | Fills the whole window with the game's image instead of fitting its aspect ratio | option | all | Kyty option |
| `KYTY_PRESENT_CAPTURE_DIR` | directory path | unset | Reads capture requests from the specified directory and writes numbered PPM images of presented frames with a JSONL index | debug | all | Architecture v2 |
| `KYTY_PRESENT_MODE` | `Fifo`, `Mailbox`, `Immediate`, any case, else stops | `Mailbox` | Vulkan present mode of the swapchain | option | all | Kyty option |
| `KYTY_VBLANK_FREQUENCY` | whole number, clamped to 30 to 360, else stops | unset | Vblank rate when `ANYPS5_VBLANK_HZ` is unset or empty; it also becomes Kyty's own vblank frequency. Unset keeps the output's 59.94 Hz and 119.88 Hz | option | all | Kyty option; `bffccd0fbf` |
| `KYTY_PSSR_UPSCALER` | `Linear`, `DLSS`, `FSR`, any case, else stops | `Linear` | Upscaler of the PSSR path; `DLSS` and `FSR` load the vendor's library from the folder below through `SDL_LoadObject` | option | all | Kyty option |
| `KYTY_TRINITY` | `0` or `1`, else stops | `0` | Kyty's PS5 Pro mode (`pro_enabled`), which only the DLSS and FSR upscalers read | option | all | Kyty option |
| `KYTY_DLSS_FOLDER` | path | empty | Folder that holds the DLSS library | option | all | Kyty option |
| `KYTY_FSR_FOLDER` | path | empty | Folder that holds the FSR library | option | all | Kyty option |
| `KYTY_DLSS_PRESET` | `A` to `O`, else stops | unset | DLSS preset letter, 1 to 15 inside Kyty; unset keeps its 0 | option | all | Kyty option |

### GPU threads and queues

| Variable | Values | Default | Effect | Category | Platform | Origin |
|---|---|---|---|---|---|---|
| `KYTY_GPU_PIPELINE` | a number (base 0), else stops: `0` runs the whole GPU inline on one thread, `1` means every stage, other values keep the bits `1` recording, `2` command processor, `4` resolve | every stage (`7`) | Which stages of the emulated GPU run on threads of their own | perf | all | Kyty import |
| `KYTY_GPU_THREAD_CPUS` | unset, empty, `off`, or up to five logical CPUs separated by commas: command processor, execution, recording, resolve, host copy; else stops; on Windows a CPU the machine does not have also stops | unset | Unset or empty: each stage keeps to the CPUs of the largest last-level cache, on Windows pinned to one core of it each. `off`: no placement. A list pins the stages; stages past its end keep KytyPS5's `{4, 6, 8, 10, 2}`. See [below](#details) | perf | all | Kyty import; Linux default `c06a623c12` |
| `KYTY_GPU_SPIN_US` | microseconds; text that is not a number reads as `0` | `2000` | How long a pipeline thread spins on an empty or full handoff before it waits in the kernel; `0` never spins | perf | all | Kyty import |
| `KYTY_FAST_TLS` | `0` turns it off, any other value or unset leaves it on | on | Serves the emulated TLS of `libSceAgcDriver.prx`'s own `thread_local` variables from one native TLS slot instead of libgcc's `__emutls_get_address`, whose `pthread_getspecific` takes a spin lock on every access and whose storage a thread frees before its `thread_local` destructors run, which corrupts the heap when the thread exits (#116); a thread's slot storage is freed after those destructors; variables of other modules keep libgcc's | perf | Windows | AnyKyty |
| `KYTY_REPLAY_GPU_PAGE_READS` | `0` turns it off, any other value or unset leaves it on | on | A guest read that faults on a GPU-owned page, on bytes no GPU write is near, is replayed on the backing view instead of waiting for a readback; instructions that write memory or read the shifted register are never replayed; `0` waits for the readback as before; on Windows the replay ends on the single step exception of the vectored handler | perf | all | AnyKyty |
| `KYTY_READBACK_TRACE` | `1` enables tracing | off | Writes buffer readback timing and submitted copy payloads to stderr. For recognized guest `REP STOS` write faults, `bulk_store_begin` and `bulk_store_bytes` describe the remaining destination range, and `bulk_store_copy_bytes` counts submitted copy bytes that overlap it. The range describes intended writes before the guest resumes. On the copy queue the trace observes the writer timeline before waiting on the copy fence. | debug | all | AnyKyty |
| `KYTY_REPLAY_AFTER_READBACK` | `0` turns it off, any other value or unset leaves it on | on | A guest read that faults on bytes the GPU wrote no longer waits for the execution thread to release the page after the copy; the copied bytes are read by replaying the instruction on the backing view, and the release is posted without waiting; an instruction the replay cannot serve waits for the release as before; `0` always waits for the release | perf | all | AnyKyty |
| `KYTY_HOT_PAGE_WRITE_WATCH` | `1` turns it on, any other value or unset leaves it off | off | Linux: a watched page the guest writes twice within a second stops faulting; it stays writable under asynchronous userfaultfd write protection, and its writes are collected with `PAGEMAP_SCAN` when a submission starts, when a memory wait or semaphore passes, before a CPU flip, and before the GPU writes a range that holds it; a page idle for 4 s, or whose mapping changes, goes back to `mprotect`; `[kyty-hot-pages]` sums it up every 10 s; off by default because the collections cost more than the faults they remove in a city scene, where memory waits pass thousands of times a second | perf | Linux | AnyKyty |
| `KYTY_MARK_PROGRAMS` | shader hashes in hexadecimal, `0x` optional, separated by commas, spaces or semicolons | unset | Debug marking: each listed program writes a magenta and green checkerboard of 8-pixel squares instead of its colour outputs (pixel shaders, float, unsigned and signed targets) and of the texels it stores to images (any stage), so what it draws can be recognized on screen. One `[kyty-mark]` line at start gives the count. The modules of a listed program are translated again: the shader store neither serves nor keeps them, so the store stays unmarked | debug | all | AnyKyty |
| `KYTY_MIRROR_CHECK` | `0` or `1`, else stops | `0` | The buffer cache keeps no buffers of its own: every range the GPU uses is served from one sparse buffer that mirrors the guest memory (offset and device address follow the guest address). Its 64 KiB blocks are requested when a range first reaches them and bound by a thread of their own before the submission that first uses them, which waits for the bind on the GPU; the uploads and the passes that keep the mirror up to date run over the dirty pages of requested blocks; under budget pressure (less than 256 MiB of margin), the blocks used least recently are read back and unbound, oldest first, at most 32 MiB a second, never one used in the last 80 frames, and the blocks reached by device address last. A range used from the mirror while one of its blocks is not bound (a readback, a copy) is counted in the `[kyty-mirror]` summary every 10 s; `1` stops at the first one with its address. `vkCmdUpdateBuffer` into the mirror always stops | debug | all | AnyKyty |
| `KYTY_DISABLE_DEVICE_MEMORY_REPORT` | `1` enables it | off | Skips the Vulkan device-memory-report callback. Standard heap budget reporting remains available | debug | all | Architecture v2 |
| `KYTY_SYNC_SPARSE_BINDS` | `1` enables it | off | Waits on the host for dedicated sparse-buffer binds before submitting dependent work | debug | Windows NVIDIA | Architecture v2 |
| `KYTY_HOST_IMPORT_AUDIT` | `1` enables it | off | Emits timestamped `[kyty-host-import]` samples at most four times per second plus a final sample. Separates populated-run checks, whole-range fallback and unchecked imports. Reports the checked span, selected runs, cumulative Vulkan allocation count and bytes, and live allocations and bytes for each path. Counts measure Vulkan allocations, including imports that are released after a failed buffer bind. Compare live Vulkan allocation bytes against the host working set to assess physical residency | debug | all | Architecture v2 |
| `KYTY_HOST_IMPORT_BUDGET_MB` | MiB, a positive integer | the driver's budget | Lowers the budget that host-memory imports are checked against (the budget of the import type's memory heap from `VK_EXT_memory_budget`, less an eighth of it and at least 256 MiB): an import that would take the heap past it is refused, and the range is read through the mirror. It can only lower the driver's budget; an invalid value is ignored with a warning. Use it to simulate a host with less RAM | debug | all | Architecture v2 |
| `KYTY_HOST_IMPORT_DMA_BUF` | `1` enables it | off | Exports populated guest backing through `/dev/udmabuf` for the renderer to import. Requires an accessible exporter, Vulkan DMA-BUF support, and sparse backing queries | experimental | Linux | Architecture v2 |
| `KYTY_MIRROR_RESIDENCY_TRACE` | `1` enables tracing | off | Writes bounded `[kyty-residency]` JSON records to stderr with sparse-mirror decisions, completed bind and unbind batches, and whole-chunk bytes freed. `python3 tools/kyty_residency_replay.py <log>` verifies the captured decisions, compares rankings at the same budget, and reports observed rebinds. | debug | all | AnyKyty |
| `KYTY_IMAGE_HEAP_SLOT_CHECK` | `1` turns it on, any other value or unset leaves it off | off | After each submission that ran the image heap fill pass completes, reads back the slot words the GPU wrote for every active view and compares them with the slots the CPU expects; mismatched slots, late ones (still `0`), extra non-zero slots and ring misses are counted on a `[kyty-image-heap] slot check` line | debug | all | AnyKyty |
| `KYTY_SUSPEND_POINT_DEPTH` | 1 to 64, else stops | `8` | Suspend points the GPU may have in flight; `1` is KytyPS5's behaviour. See [below](#details) | perf | all | `b370e0778c` |
| `KYTY_PROGRAM_LOCK` | `narrow` or `wide`, else stops | `narrow` | Scope of the program-cache lock; `wide` is upstream's scope and endless spin. See [below](#details) | perf | all | `6d40e04a28` |
| `KYTY_LOCK_STATS` | `0` or `1`, else stops | `0` | Every period, `[lock-stats]` lines on stderr: wait and hold times of the lock per thread and per acquisition site, and the guest reads of `GetProgram` inside and outside the lock | debug | all | `6d40e04a28` |
| `KYTY_LOCK_STATS_PERIOD` | whole seconds, 1 to 3600, else stops | `5` | Seconds between two `[lock-stats]` reports | debug | all | `6d40e04a28` |

### Draws, tables and shaders

The table draws are GPU-driven draws of a shader pair's table programs.

| Variable | Values | Default | Effect | Category | Platform | Origin |
|---|---|---|---|---|---|---|
| `KYTY_DRAW_TEMPLATES` | `0`, `1`, `2`; other text reads as `1` | `2` (KytyPS5: off) | Draw templates: `1` turns them on, `2` also keys them by the draw's registers and takes the pipeline and render targets from them | perf | all | Kyty import; on by default `50d7c13842` |
| `KYTY_DRAW_BUFFERS` | `1`; other text is off | on (KytyPS5: off) | Copies the small read-only buffer ranges of a draw to the stream buffer together before its stages bind them | perf | all | Kyty import; on by default `50d7c13842` |
| `KYTY_RUNTIME_TABLE_LEGACY_BUDGET` | `0` or `1`; empty counts as unset, else stops | `0` | `1` trims retained runtime image table states at 2,097,152 descriptors. The default trim threshold is 16,777,216 descriptors | perf | all | Architecture v2 |
| `KYTY_TABLE_RUNTIME_EXACT_CAPACITY` | `1` enables it | off | Uses the requested descriptor count for large runtime image table sets on discrete NVIDIA devices | perf | Windows NVIDIA | Architecture v2 |
| `KYTY_TABLE_XPR` | `0`, `1`, `2` (read in base 0) | `2` | Table draws: `0` off, `1` on, `2` also continues runs of clean draws, which the command processor's `DrawStateObserver` finds | perf | all | Kyty import |
| `KYTY_TABLE_DESCRIPTOR_WRITES` | `0` or `1`; empty counts as unset, else stops | `1` when the device's `VkPhysicalDeviceDriverProperties::driverID` is `VK_DRIVER_ID_MESA_RADV`, else `0` | A draw whose image tables are reused but whose ring set is not current fills each table with descriptor writes from the table's host copy; a slot whose image view is not proven alive is still copied. `0` copies each table's whole capacity from its persistent set; on RADV those copies took most of the execute thread's time in a CPU profile, on NVIDIA the writes were slower | perf | all | AnyKyty |
| `KYTY_TABLE_RESOLUTIONS` | `1` to `4096`; empty counts as unset, else stops | `256` | Entries of the cache that resolves the image tables of the normal draw path, one per table key, least recently used evicted. Evicting or renewing an entry invalidates only the table states that use it (one generation per entry), and the elements of all entries are kept under the 8 × 65,536 of the old cache by clearing the least recently used entries. Kyty's cache kept 8 entries and one generation for all, so creating, evicting or clearing any entry made every table state resolve its tables again; a tester's title rebuilt its table states 1,355 times every 10 s that way (#99). The switch back to it, `KYTY_TABLE_RESOLUTION_LEGACY`, was removed | perf | all | AnyKyty |
| `KYTY_TABLE_MEMO_VERIFY` | number | `0` | Every Nth memo hit is checked against the full path, and a difference is counted | debug | all | Kyty import |
| `KYTY_TESSELLATION` | `0` or `1`, else stops | `1` | Draws patch primitives with tessellation; `0` drops them before their programs are looked up or prepared | option | all | Kyty option |
| `KYTY_OCCLUSION_QUERIES` | `0` or `1`, else stops | `1` | Host occlusion queries, which need the device's `hostQueryReset`; `0` turns them off | option | all | Kyty option |
| `KYTY_RELAXED_SHADER_FLOAT` | `0` or `1`, else stops | `0` | Relaxes the shader recompiler's float rules (min and max, trigonometric functions) for speed | experimental | all | Kyty option |
| `KYTY_F32_PRODUCT_NO_CONTRACTION` | `0` is off | on | An f32 add or subtract of a `V_MUL_F32` product, directly, negated, or through a bitcast or the EXEC select of a VGPR write, is `NoContraction`, so the driver cannot fuse the two into one FMA that rounds once (`V_MUL_F32` rounds its product). Read at start into the shader recompiler's profile, which is part of the shader store header, so changing it rebuilds the store and an A/B takes two sessions. Temporary: it goes once its GPU cost is measured | compat | all | KytyPS5 #1622 |
| `KYTY_SELECT_GUARDED_LOADS` | any non-empty value other than `0` enables it | off | Uses branchless SPIR-V `OpSelect` guards for robust buffer loads instead of conditional branches | perf | all | AnyKyty |
| `KYTY_STRUCTURED_JUMP_TABLES` | any non-empty value other than `0` enables it | off | Structurizes `S_SETPC_B64` jump tables in the shader recompiler instead of falling back to the unstructured dispatcher | perf | all | AnyKyty |
| `KYTY_WAVE_SPLIT_CHECK` | dispatch period, `0` turns it off | `0` | On GPUs without wave64 compute, a wave64 compute program whose workgroup is whole waves (64 to 1024 threads) runs each wave as two 32-wide subgroups that exchange cross-lane values through workgroup memory, and only a program the split refuses runs in lane pairs (every instruction twice). The halves of a workgroup of several waves wait on each other through a counter in workgroup memory, which only pays when the split gives each lane twice the registers and the program needs them: such a workgroup is split only with at most 512 threads and a loop that carries at least 48 values, or when its lanes store different values to one workgroup memory word (the split makes the last lane win, as on RDNA, which lane pairs do not), and otherwise stays in lane pairs. With this setting, one direct dispatch in N of every split program is played twice: split module, outputs (buffers and images) saved and previous contents restored, then lane pair module, whose outputs stay; every other check plays the lane pair module twice instead, as a witness of what the program leaves to the order of its atomics. A compute pass counts the output dwords that differ, and a `[kyty-split-check]` line gives the first check and the first witness of each program and every check or witness that differs, with the first differing dword, the output it falls in and both values; one in 16 N once a program passed 4 checks. Programs whose outputs cannot be replayed, as for `KYTY_RT_CHECK`, or whose lane pair module has as many SPIR-V words as the split one are not checked (one line says why). The lane pair module is translated by the background compile workers: a check waits until it is ready | debug | compute | AnyKyty |
| `KYTY_FALLBACKS` | `0` or `1`, else stops | `1` on Linux, `0` on Windows | Where the emulator would stop on something Kyty does not handle and a safe way on exists, it takes it and logs one `[HACK]` line per source (see [Details](#details)); `0` stops as before | compat | all | AnyKyty |
| `KYTY_SKIP_SHADERS` | shader hashes in hexadecimal, `0x` optional, separated by commas; an entry that does not parse is ignored with a warning | unset | The recompiler refuses each listed shader, so its draw or dispatch is skipped with one `[HACK]` line, and the program is never handed to the driver; a way past a shader whose pipeline makes the driver crash | compat | all | AnyKyty |

### Memory, readbacks, flips and labels

| Variable | Values | Default | Effect | Category | Platform | Origin |
|---|---|---|---|---|---|---|
| `KYTY_DIRECT_MEMORY_PAGES` | `private` (Linux only), `populate` or `demand`, else stops | Linux: `private` where it works, else `populate`; Windows: `populate` | How the host backs direct memory, so a game's first write to fresh direct memory does not fault once per 4 KiB page on its own thread: `private` puts it in a file on a tmpfs mounted with `huge=within_size` in a private user and mount namespace (2 MiB pages, memory resident only where written), `populate` pre-reads each new mapping while a quarter of host memory (Linux and Windows, at least 2 GiB on Windows) stays available afterwards (resident memory grows by everything mapped; Linux keeps the memfd and uses `MADV_POPULATE_READ`, Windows reads the new view with `ReadProcessMemory`, 64 KiB per call, on several threads and stops at the first page that is no longer readable, so a mapping that another thread removes or protects meanwhile is left as it is), `demand` is the old 4 KiB demand paging. On Linux, unset tries `private` and falls back to `populate` where the namespace or the mount is refused, for example by Ubuntu's AppArmor policy or `shmem_enabled=deny`, while `private` set explicitly stops there instead; on Windows, unset is `populate` and `private` stops; the log names the backing | perf | all | AnyKyty |
| `KYTY_WRITE_BACK_IMAGES` | `0` or `1`, empty counts as unset, else stops | on | Copies the queued readbacks back at each `ACQUIRE_MEM` or `RELEASE_MEM` with GL2 write-back and at each flip; `0` is KytyPS5's behaviour. See [below](#details) | compat | all | `9d957fd81e` |
| `KYTY_URGENT_WRITEBACK_WAIT` | `0` turns it off, any other value or unset leaves it on | on | A guest thread that faults on a page whose texture write-back is still in the open command buffer sends the flush on the urgent queue and waits for that submission itself, instead of queueing the flush behind every operation the command processor has queued; `0` sends it through the ordinary command queue | perf | all | AnyKyty |
| `KYTY_TILE_VIA_VRAM` | `0` or `1`, empty counts as unset, else stops | on | Tiles a tiled image's readback in device-local memory, then copies it once to the host; `0` is KytyPS5's behaviour. See [below](#details) | perf | all | `08c666a175` |
| `KYTY_TEXTURE_BASE_TRIM` | `0` or `1`, empty counts as unset, else stops | on | A sampled texture whose descriptor starts at a coarser level (`BASE_LEVEL`) is kept without its finer levels, which the hardware cannot fetch: the host image holds the chain from that level, or from the closest finer level whose layout matches the guest's, and a later descriptor with a finer base level makes a larger image. A texture stays whole when an image the GPU wrote or rendered to overlaps it. Logs `[kyty-base-trim]` at the first cut and every 4096 after. `0` keeps every level | perf | all | AnyKyty |
| `KYTY_COMPARE_WRITE_BACK` | `0` or `1`, empty counts as unset, else stops | on | An image readback writes guest memory only where the GPU result differs from the bytes read when the readback was recorded and the guest bytes still hold that read; `0` writes the image's whole footprint, KytyPS5's behaviour. See [below](#details) | compat | all | AnyKyty |
| `KYTY_EARLY_FLIP` | `0` or `1`, empty counts as unset, else stops | on | Completes a guest flip once its command buffer is submitted, on a thread of its own; `0` is KytyPS5's behaviour. See [below](#details) | perf | all | `499dfc3f39` |
| `KYTY_LABELS_AROUND_GPU_WRITES` | `0` or `1`, empty counts as unset, else stops | on | Write supported immediate-value `RELEASE_MEM` labels on GPU-written pages through the GPU mirror. With `0`, drain before writing these labels. See [below](#details) | perf | all | AnyKyty |
| `KYTY_VMA_SMALL_TEXTURE_POOL` | `0` or `1`; unset uses the VRAM heuristic | off on discrete GPUs with at most 12 GiB local VRAM, on otherwise | Controls the dedicated VMA small-texture pool (up to 128 KiB sampled textures); disabling on 10 to 12 GiB discrete GPUs avoids splitting shared VRAM headroom into extra 16 MiB pool blocks | perf | all | AnyKyty |
| `KYTY_VMA_HEAP_TEXTURE_POOL` | `0` or `1`; unset leaves it on | on (8 MiB blocks / 4 MiB max texture on discrete GPUs with at most 12 GiB local VRAM) | Controls the dedicated VMA pool for image-heap textures; `0` disables the separate heap-texture pool | perf | all | AnyKyty |

### Pipelines and shader store

This build does not read KytyPS5's `KYTY_PIPELINE_PRECOMPILE`: stopping the game while the manifest's pipelines compile needs the helper processes and a way to stop the guest threads, and this build has neither, so the game never stops for them.

Compute pipelines of 50,000 SPIR-V words or more are kept as Vulkan pipeline binaries (`VK_KHR_pipeline_binary` with `VK_KHR_maintenance5`) when the driver offers both, in a Release build with the persistent pipeline cache and the shader cache on, outside `KYTY_GRAPHICS_DEBUG_DUMP` and the manifest recording. When `VkPhysicalDevicePipelineBinaryPropertiesKHR` reports `pipelineBinaryInternalCache`, `pipelineBinaryInternalCacheControl`, and `!pipelineBinaryPrefersInternalCache`, device creation also chains `VkDevicePipelineBinaryInternalCacheControlKHR` with `disableInternalCache = VK_TRUE` (falling back without it, then without both extensions, if `vkCreateDevice` fails). In addition, `KytyShim::StartRuntime()` isolates NVIDIA's driver disk cache before Vulkan loads (`__GL_SHADER_DISK_CACHE_PATH=_PipelineCache/nv-glcache`, `__GL_SHADER_DISK_CACHE_APP_NAME=anyps5-kyty`, 16 GiB cap, skip cleanup) when persistent shader caching is enabled and neither `__GL_SHADER_DISK_CACHE=0` nor a user `__GL_SHADER_DISK_CACHE_PATH` is set. Each pipeline is one file, `_PipelineCache/<title stem>.compute-v1/<device>-<pipeline key>.bin`, named after XXH3 of the device (vendor, device, driver version, driver ID and pipeline cache UUID) and of the driver's key for that pipeline (`vkGetPipelineKeyKHR`), and holding both and each binary with its XXH3. The driver's global key is not read: on the NVIDIA 595.99 driver, `vkGetPipelineKeyKHR` without a pipeline overruns its stack on a device with many features enabled. The names depend on the SPIR-V, the layout and the device, not on the recompiler stamp, so the directory can be shared by stamps and by processes, and may be a link. The NVIDIA pipeline cache UUID differs with and without `DISPLAY`, so the two kinds of sessions keep separate files. A pipeline is restored from its file without compiling; a file with another key, a wrong size or a wrong checksum is ignored and the pipeline is compiled and written again. A file is written to a unique temporary name, then renamed. A pipeline found in the Vulkan pipeline cache is taken from there and gets no file. `kyty_precache` writes the same files.

| Variable | Values | Default | Effect | Category | Platform | Origin |
|---|---|---|---|---|---|---|
| `KYTY_ASYNC_PIPELINES` | `0`, `1` or `2`, else stops | `1` | No draw is skipped while its pipeline compiles. `1`: for a draw that only changes the picture, and is not a small colour target, the pipeline is created on a background thread; the draw sleeps up to 20 ms until that thread has built it, then builds it itself if the thread has not started it yet, or sleeps until the thread has finished it. `2`: when every target of the draw was drawn in one of the two frames before, draws into a small colour target, counted by an occlusion query, with a small pipeline or with no depth and small vertex programs take the same route, and a new pipeline is first looked up in the driver cache or linked from ready stage libraries at once; when that fails, the draw builds it at once instead of waiting 20 ms. A draw into a target that was not drawn just before is handled as with `1`. With both, draws whose programs write memory or whose targets are linear, and dispatches, build their pipeline at once. `0` builds every pipeline on the draw thread | perf | all | Kyty option |
| `KYTY_ASYNC_PIPELINE_THREADS` | positive integer clamped to `[1, 16]`, else default | `clamp(hw/4, 3, 8)` | Number of background worker threads used by asynchronous pipeline creation | perf | all | AnyKyty |
| `KYTY_PIPELINE_LIBRARIES` | `0` is off | on | Links graphics pipelines from per-stage pipeline libraries (`VK_EXT_graphics_pipeline_library`); off on RADV, where some fast-linked pipelines hang the GPU | perf | all | `76827a9140` |
| `KYTY_PIPELINE_CHAIN_THREADS` | whole number, clamped to 1 to 16 | `4` | Threads of the pipeline chain above; a value above 16 runs 16 threads and logs one `[kyty-gpl]` line | perf | all | `51c397b379` |
| `KYTY_ADMISSION_RESERVE_MB` | whole number of MiB above 0; anything else keeps the default | a fifth of RAM, 4 to 12 GiB | Free memory that pipeline compile admission keeps for the title: a driver compile starts only while its memory estimate fits in the free memory above this reserve. `tools/precache/precache` starts a compute translation only above the same reserve. A lower value lets more compiles run at once on a machine with little RAM, at the risk of running out | perf | all | AnyKyty |
| `KYTY_ADMISSION_JOB_CAP_MB` | whole number of MiB above 0; anything else keeps the default | a quarter of RAM, at most 16 GiB | Largest memory estimate admission uses for one driver compile, at least 256 MiB; the estimate of a bigger shader is cut to it | perf | all | AnyKyty |
| `KYTY_ADMISSION_AWAITED_WAIT_MS` | whole number of milliseconds, at most 30000 (a larger value counts as 30000); anything else keeps the default | `1000` | How long a pipeline compile that a draw or dispatch is blocked on (awaited or promoted) waits for free memory while no other compile runs, before it starts anyway. Other compiles wait 30 s. A longer wait stalls the title for that long at every such compile when free memory stays low | perf | all | AnyKyty |
| `KYTY_SHARE_EMPTY_BUFFERS` | `0` is off | on | A shader buffer slot whose V# has `num_records = 0` does not make a shader variant of its own. Its reads return zero and its writes are dropped, as on the console, and that holds for the module built for the slot bound: a raw slot of a compute shader that reads its stride at run time and a scalar slot take the bound form, and a draw or dispatch with such a slot uses a module already built for the other slots when every formatted component it reads gives the same out-of-range value. A module built for such a draw takes the bound form of a slot from a module already built. Manifests recorded before this setting read their empty forms back the same way. `0` builds one variant per combination of empty and bound slots | perf | all | AnyKyty |
| `KYTY_GENERIC_COMPUTE_CHECK` | `1` enables it | off | Compares output ranges and GPU timings for matching ready generic and exact compute pipelines | debug | all | AnyKyty |
| `KYTY_GENERIC_COMPUTE_VARIANT` | `0` is off | on | A dispatch of a compute shader that already has a module, whose descriptor tables of images or samplers take a new shape (other slots with several descriptors, more candidates, a new numeric class in the image heap), runs at once on a module already built for a wider shape: the search tables and heap words of the dispatch are copied into that module's layout, and every key reaches the same descriptor, so the result is the same. A module whose pipeline is ready is preferred. When no module can take the shape, the module built is the union of the shapes already built for the shader, with room to grow, instead of the shape of the dispatch alone. `0` builds and waits for one module per shape. `KYTY_AB` can change it at a flip; its arms differ only for shapes first seen during a phase (see [Details](#details)) | perf | all | AnyKyty |
| `KYTY_PIPELINE_COMPILE_AUDIT` | `1` enables it | off | Probes guest pipeline creation, including graphics library creation and linking, with Vulkan compilation disabled. `[kyty-driver-pipeline]` records proven no-compile results and calls that would require compilation. In `create` mode the latter continue through normal creation. `lookup` mode already forbids compilation. `unverified` marks probes without a usable result. `source=startup` marks background startup jobs and `source=promoted` startup jobs that a draw or dispatch waited for; the audit reports the former apart from the title's own work. Enable `KYTY_SHADER_VARIANT_LOG=1` as well and pass the run's stderr to `python3 tools/kyty_precook_audit.py` to check the observed interval after guest entry | debug | all | AnyKyty |
| `KYTY_PIPELINE_STALL_LOG_MS` | milliseconds; text that is not a number reads as `0`, which logs every one | `100` | Logs a `[kyty-gpl]` line for a pipeline stall or shader translation that takes at least this long. If explicitly set, also logs completed `vkCreateComputePipelines` calls at or above the same threshold, with elapsed time, shader hash, module ID, SPIR-V word count, lookup or create mode, and Vulkan result, and `[kyty-frames]` lines: presentation gaps over 250 ms, and every 10 s the counts of gaps over 50 ms, 250 ms and 1 s. A graphics or compute stall line ends with `why=`, the reason it was not skipped | debug | all | `76827a9140` |
| `KYTY_PLAYING_DRIVER_JOBS` | positive integer clamped to `[2, 16]`, else default | `4` | Maximum concurrent background manifest driver compilations allowed once gameplay has started | perf | all | AnyKyty |
| `KYTY_PLAYING_DRIVER_WORDS` | positive integer clamped to `[100000, 16000000]`, else default | `1000000` | Maximum total SPIR-V words admitted to concurrent background manifest driver compilations once gameplay has started | perf | all | AnyKyty |
| `KYTY_PGO_DUMP_SECONDS` | seconds; `0` or unset is off | off | In an instrumented build (`-DKYTY_PGO_GENERATE=ON`), writes the profile counters every this many seconds, since a converted game does not run its exit handlers | debug | all | `a1b17740ba` |
| `KYTY_PGO_WRITE_SECONDS` | whole number of seconds; `0` writes only at exit | `60` | In an instrumented `kyty_gpu.prx` (`-DANYPS5_KYTY_DLL=ON -DANYPS5_KYTY_DLL_PGO=GEN`), writes the profile counters to `kyty_gpu-<pid>-<seconds>s.profraw` every this many seconds, since a converted game does not run its exit handlers | debug | Windows | AnyKyty |
| `KYTY_PGO_DIR` | directory | the build's `ANYPS5_KYTY_DLL_PGO_DIR` | In an instrumented `kyty_gpu.prx`, the directory the `.profraw` files go to | debug | Windows | AnyKyty |
| `KYTY_PIPELINE_MANIFEST` | `0` or `1`, else stops | `1` | Warms the pipelines listed in the title's manifest (shipped with the assets, or recorded in an earlier session) at start | perf | all | Kyty option |
| `KYTY_AUTO_PRECOOK` | `0` or `1`, else stops | `1` | On a title's first launch with no existing compute or shared manifest and no matching `.autoprecook` receipt, scans `/app0`, extracts compute creation headers, writes `<STEM>.code`, `<STEM>.compute.kpm`, and `<STEM>.autoprecook`, and cooks those pipelines before guest entry. Subsequent launches reuse the cache and skip the scan. `0` turns it off | perf | all | AnyKyty |
| `KYTY_REGISTRATION_PRECOMPILE` | `0` or `1`, else stops | `1` | When the title registers an uncached compute or plain vertex shader at runtime, queues low-priority background precompilation on the manifest worker pool after startup finishes (compute SPIR-V plus Vulkan pipeline binary, plain vertex generic graphics module) without blocking guest entry or the startup screen. Already-cached and manifest-listed shaders do zero extra work. `0` turns it off | perf | all | AnyKyty |
| `KYTY_STARTUP_CHECKPOINT_SCOPE` | `1` enables it | off | Scopes strict startup readiness to the validated saved usage checkpoint. Requires matching exact and predictive manifests and a recorded use order | debug | all | Architecture v2 |
| `KYTY_STARTUP_REQUIRE_READY` | `1` enables it | off | Requires startup pipelines to be ready before entering the title. Requires a nonzero startup wait | debug | all | Architecture v2 |
| `KYTY_STARTUP_WAIT_SECONDS` | whole seconds from 0 to 4294967295 | `900` | Seconds the title waits at video open for the startup pipelines. With `0` the title starts immediately: the startup jobs run in the background at low priority. Every startup worker loads pipelines from the driver cache; a job that misses the cache waits in a compile queue that runs at most 3 driver compilations at a time, so the loads never wait for them. A draw or dispatch that needs a startup pipeline creates it at once from the driver cache, or moves its compilation ahead of the queue into the place kept for the title. A stall of 120 seconds also ends a wait | user | all | Kyty option |
| `KYTY_RECORD_PIPELINE_MANIFEST` | `0` or `1`, else stops | `0` | Records the pipelines of the session as a manifest even when the manifest is off; the shader store is not used while it records | debug | all | Kyty option |
| `KYTY_STRICT_PIPELINE_MANIFEST` | `0` or `1`, else stops | `0` (the build's `KYTY_STRICT_PIPELINE_MANIFEST_DEFAULT`) | A pipeline of a shipped manifest that fails to build stops the emulator instead of being dropped | debug | all | Kyty option |
| `KYTY_SHADER_CACHE` | `0` or `1`, else stops | `1` (KytyPS5: `0`) | Keeps recompiled shaders in `_PipelineCache/<title id>.shaders` and warms them up at start; a Release build only, and not while `KYTY_GRAPHICS_DEBUG_DUMP` or the manifest recording is on. A second start loads them instead of translating the shaders again: on a 16-core Ryzen with an RTX 5080, one title loaded 900 modules and 314 pipelines in 534 ms where it had translated 610 modules in 2.4 to 3.0 s, with the same frame rate and the same images. The first start of a title gains nothing | perf | all | Kyty option; on by default in AnyKyty |
| `KYTY_SHADER_CACHE_STAMP` | integer in base 0, else ignored | the stamp the build computes from the shader recompiler's sources | Replaces the stamp written in the shader store's header; `0` turns the store off | debug | all | `4749ffc567` |
| `KYTY_SHADER_CACHE_SHARED` | `1` shared, any other value per-thread | shared, except per-thread with NVIDIA's driver | One shared Vulkan pipeline cache for the warm-up threads, or one cache per thread | perf | all | `4749ffc567` |
| `KYTY_PIPELINE_WARMUP_RELEASE` | `0` keeps them, any other value releases | on | With the pipeline manifest off, each compute pipeline the shader-store warm-up creates is destroyed as soon as it is created, so the warm-up only fills the driver cache; the first dispatch of each creates it again from that cache, as the manifest does with the compute pipelines it found cached | perf | all | AnyKyty |
| `KYTY_COMPUTE_DISPATCH_ORIGINS` | `1` enables it | off | Logs the first observed command packet for a queued or synchronous compute pipeline variant. The combined backend can also record the native AGC emitter return address | debug | all | AnyKyty |
| `KYTY_SHADER_VARIANT_LOG` | `1` logs builds, `2` adds key details | off | Logs one `[kyty-variant] build` record per successful shader module build, including ahead and manifest compilation. Cache hits and stored-module restores produce no record. The module ID and separate static-state, buffer, image, sampler and linked-code fingerprints identify changing inputs without dumping shader code. The record includes the compiled push-data start and the requested cursor as separate values. `2` appends indexed `static_words` and hashes of each serialized image-specialization key in `image_keys`, without image payloads. Compare two level-2 captures with `python3 tools/kyty_variant_diff.py before.log after.log`; its output separates changed key fields from builds not observed in both runs. When the build also produces a plain pixel module, `plain_module` gives its ID and `plain_spirv_words` gives its SPIR-V word count. With `KYTY_GENERIC_COMPUTE_VARIANT`, `[kyty-variant] serve` names the wider module a compute dispatch runs on (once per shape and module), `widen` the shape built instead of the dispatch's own, and `specialize` a module queued for the background compile threads | debug | all | AnyKyty |
| `KYTY_FUZZ_PAD` | any value | unset | Read by the shader recompiler harness (`KytyShim/fuzz/ShaderRecompilerRun.hpp`), which only the libFuzzer targets and `kyty_shim_recompiler_robustness` link, never the emulator: pads its copy of the shader with 16 zero words, so that a decoder read past the last word stays inside the buffer and the fuzzer goes on to the defects behind it | debug | Linux | AnyKyty |
| `KYTY_FUZZ_SPIRV` | `abort`, `off`, any other text | unset, which does not validate | Same harness: runs `spirv-val` (Vulkan 1.3) on the SPIR-V the recompiler produced; `abort` stops on a module it refuses, any other text except `off` logs one `SPIRV-INVALID` line per distinct message | debug | Linux | AnyKyty |
| `KYTY_FUZZ_SPIRV_DIR` | directory | unset | Same harness, with `KYTY_FUZZ_SPIRV` set to log: writes the input of each distinct refused module there as `invalid-<n>.bin` | debug | Linux | AnyKyty |

### Ray tracing

| Variable | Values | Default | Effect | Category | Platform | Origin |
|---|---|---|---|---|---|---|
| `KYTY_NATIVE_RT` | `0` or `1`, else stops | unset | Unset: native ray tracing when the device has `VK_KHR_acceleration_structure`, `VK_KHR_ray_query` and `VK_KHR_deferred_host_operations` with their features, emulated otherwise. `1`: native, and a stop when the device cannot. `0`: emulated. KytyPS5's own default is off | perf | all | Kyty option; on by default `8a29429250` |
| `KYTY_RT_STATS` | `0` or `1`, else stops | `0` | With native ray tracing, shaders count their queries and an `[RT]` summary of the last 10 seconds is logged. Instrumented runs keep their shader store, pipeline manifest, shader code, use order and Vulkan pipeline cache under `_PipelineCache/rt-stats/`, leaving the normal caches intact. GPU measurements use different shaders from normal runs | debug | all | Kyty option |
| `KYTY_RT_PREPARE_LOG` | First character `1` enables it | `0` | Logs a 10-second `[RT]` preparation summary when work is present, including BLAS and TLAS counts, GPU phase timings, and BLAS arena usage | debug | all | AnyKyty |
| `KYTY_RT_ORACLE` | `0` to `15`, else stops | `1` | With native ray tracing, bit 1: the BVH intersections of compute walks no form recognizes answer from a host ray query while the guest walk code runs as written; bit 2: the walks a form recognizes are served the same way instead of their rewrite; bit 4: no form is tried; bit 8, with bit 1: the walks of pixel shaders are served too, their draws then build the host TLAS before their rendering pass. Bit 8 is off by default: `KYTY_RT_CHECK` replays dispatches, not draws | perf | all | AnyKyty |
| `KYTY_RT_CHECK` | dispatch period, `0` turns it off | `0` | With native ray tracing, one dispatch in N of every program served natively (`ShaderModule::guest_traversal` false, `bvh` and `ray_query`) is played twice: native variant, outputs saved and previous contents restored, then emulated variant, whose outputs stay; a compute pass counts the output dwords that differ and one `[RT] check` line per check is logged; one in 16 N once a program passed 4 checks. Programs that write through device addresses, GDS, self-sized buffers, indirect write tables or image tables are not replayed (one line says why). The emulated variant is translated by the background compile workers: a check waits until it is ready. Decisions go to `_PipelineCache/<title>.rt` and are reused while the check is on and the recompiler stamp, host stamp, effective oracle bits and PPM tolerance all match. A fallback holds for its session only | debug | compute | AnyKyty |
| `KYTY_RT_CHECK_PPM` | 0 to 1000000 | `1000` | Fraction of differing output dwords, in parts per million, above which a check fails | debug | compute | AnyKyty |
| `KYTY_RT_CHECK_STRIKES` | 1 to 1000 | `3` | Failed checks in a row after which the program uses its emulated variant for the rest of the session (one `[RT] check … falls back` line) | debug | compute | AnyKyty |
| `KYTY_MEMORY_BUDGET_MB` | MiB, a positive whole number; empty counts as unset, any other value keeps the automatic limit and logs a warning | unset: on a discrete GPU, each device-local heap of 4 GiB or more is limited to its budget at start (VK_EXT_memory_budget, else its size) less a reserve of 3 GiB for the desktop and for the memory the driver keeps outside the allocator (pipeline code, which the memory budget extension does not count), or a quarter of that budget when it is smaller than 12 GiB | Sets the allocator limit for each large device-local heap and caps the target of texture eviction and spill and of guest mirror eviction (blocks unused for 3 s and 3 frames, whole 32 MiB chunks first, up to 512 MiB a pass from 256 MiB below the target, checked before each command operation, one pass a second and sooner when 64 MiB of new blocks arrive under pressure; read-ahead waits while under pressure; a new mirror chunk that would take the card past the target goes to system memory, counting the mirror chunks freed since the last budget sample; free device slots are reused first, and a system-memory chunk is given back whole once all its blocks are old, with or without pressure). On discrete GPUs with memory budget reporting, that target follows the driver budget and leaves up to 1536 MiB of headroom for the card. Linux uses whole-card usage where available to account for other processes. A second allocator handles eligible overflows in system memory | perf | all | AnyKyty |
| `KYTY_RT_ARENA_MB` | MiB, empty counts as unset | a quarter of the largest device-local heap, 512 MiB to 4 GiB | Limit of the memory the native BLASes take; `0` means no limit | perf | all | Kyty import |
| `KYTY_RT_EMULATION` | `0` or `1`, else stops | `1` | `0`: no guest BVH walk code runs as ray tracing. Each intersection is served by a native ray query that replaces its walk, or served empty: the miss of its node type is returned without reading the node (box: no child; triangle: no hit), BVH8 intersections included, so rays miss. With native ray tracing the results mode (bit 32 of `KYTY_RT_ORACLE`) is tried for walks no form recognizes, and a walk it cannot derive is served empty instead of answering the guest loop from a host query; the intersections a native site keeps for guest lanes return no child too. Pixel walks are served empty instead of kept on the guest traversal. The innermost loop around each empty intersection gets an iteration counter that leaves it after 4096 iterations (65536 when the loop also does native work), on its back edge (an unconditional back edge becomes a conditional exit to the loop merge, whose values get zero on that edge), so a walk that does not end on empty results cannot hold the GPU; the compile log counts the loops left unbounded, and every empty intersection of a program that falls back to the unstructured dispatcher. `KYTY_RT_CHECK` is off (its reference is the emulated walk). A translated BVH module gets a distinct ID when its SPIR-V or binding metadata changes | perf | all | AnyKyty |
| `KYTY_RT_RESULTS` | `0` or `1`, else stops | `0` | With `KYTY_RT_ORACLE` on, bit 32 of the oracle setting: in the default mode too, a walk whose results the compiler derives by playing the walk on synthetic BVHs (`ir/passes/RayQueryResults.cpp`) is traced by one host ray query and its results are substituted after the loop, without running the guest walk code. `KYTY_RT_ORACLE=3` and `5` already do it | perf | compute | AnyKyty |

### Logs, dumps, validation and profiling

| Variable | Values | Default | Effect | Category | Platform | Origin |
|---|---|---|---|---|---|---|
| `KYTY_PRINTF_DIRECTION` | `Silent`, `Console`, `File`, any case, else stops | `Silent` | Where Kyty's log (`LOGF`) goes: nowhere, stderr beside AnyPS5's own lines, or `KYTY_PRINTF_OUTPUT_FILE` | debug | all | Kyty option |
| `KYTY_PRINTF_OUTPUT_FILE` | path | `_kyty.txt` | File of the `File` direction | debug | all | Kyty option |
| `KYTY_SESSION_LOG` | path | empty | Session log file, opened at start with a header | debug | all | Kyty option |
| `KYTY_TRACKER_TRACE` | path, empty counts as unset | unset | In a build made with `-DANYPS5_KYTY_TRACKER_TRACE=ON`, records C++ memory tracker calls and their results to a trace for offline replay. The normal build omits the recorder from tracker calls | debug | all | AnyKyty |
| `KYTY_TRACKER_TRACE_LIMIT_MB` | MiB | `8192` | Maximum tracker trace file size in an instrumented build; read only when `KYTY_TRACKER_TRACE` is set | debug | all | AnyKyty |
| `KYTY_SHADER_LOG_DIRECTION` | `Silent`, `Console`, `File`, any case, else stops | `Silent` | Anything but `Silent` makes the recompiler dump its IR; the shader dumps go under `KYTY_SHADER_LOG_FOLDER` | debug | all | Kyty option |
| `KYTY_SHADER_LOG_FOLDER` | path | `_Shaders` | Folder of the shader dumps | debug | all | Kyty option |
| `KYTY_CAPTURE_QUEUED_PIPELINES` | set to enable | unset | Logs graphics pipeline recipes and their shader inputs when queued or created. Requires an active manifest recording path | debug | all | AnyKyty |
| `KYTY_COMMAND_BUFFER_DUMP` | `0` or `1`, else stops | `0` | Writes each command buffer the title submits to a file under `KYTY_COMMAND_BUFFER_DUMP_FOLDER`, named by frame and number | debug | all | Kyty option |
| `KYTY_COMMAND_BUFFER_DUMP_FOLDER` | path | `_Buffers` | Folder of the command buffer dumps | debug | all | Kyty option |
| `KYTY_GRAPHICS_DEBUG_DUMP` | `0` or `1`, else stops | `0` | Emits debug info in the shaders and turns the shader store off; with `KYTY_PRINTF_DIRECTION` not `Silent`, logs each draw's registers and the address, format, size, pitch and tile mode of every texture its stages read, and each direct dispatch with its buffers and textures | debug | all | Kyty option |
| `KYTY_HANG_SNAPSHOT_DIR` | directory | unset | When a thread has awaited a tick for 10 s, writes `stall-<date>-tick<N>.txt` there before the `[kyty]` line that reports the stall: for each scheduler, its last ticks, whether each reached Vulkan, the semaphores its submission waits for with their values, the recording thread and the queue submission in progress; the mirror's binder, its queued binds and its semaphore; the guest operations of the unfinished ticks; the heaps; on Linux, each thread with its state, CPU use and system call, naming the device of an `ioctl`. The stall line itself, without the variable, tells the side that holds the tick: a tick not submitted to Vulkan yet is held by the CPU side (`[kyty] tick N has been awaited for 10 s and is not submitted yet … the CPU side holds it`, naming the pipeline compile waits in progress), and is called stuck after 60 s with no compile running; only a tick unfinished for at least 10 s since submission, or one held in `vkQueueSubmit` for at least 10 s, gives `[kyty] the GPU has not reached tick N`, with the semaphore its submission waits for if any; with the variable set, the start of each submission is marked with `VK_AMD_buffer_marker` and the line also says whether the GPU began the unfinished tick | debug | all | AnyKyty |
| `KYTY_GPU_BREADCRUMBS` | `1` turns it on; unset, empty or `0` is off | off | Brackets each guest operation (draw, dispatch, callback) with `VK_AMD_buffer_marker` writes at the top and the bottom of the pipe, and adds to the stall report the last operation the GPU finished and those it began without finishing, with their tick and submission. Without it, while `KYTY_HANG_SNAPSHOT_DIR` is set, only the start of each submission is marked, so that a stall says whether the GPU began the unfinished tick. Ported from flo/kyty `b4edc088` | debug | all | AnyKyty |
| `KYTY_PROFILE` | `0` or `1`, else stops | `0` | Starts the Tracy profiler, which listens on `127.0.0.1:8086` | debug | all | Kyty option |
| `KYTY_FRAME_PROFILE` | `0`, `off`, `false`, `no` or `none`, or a directory | on, in `_FrameProfile/<date>_<time>/` of the working directory | Profiles every run by default; `0` or `off` turns it off and a directory uses that folder as it is, with no pruning. Writes `<folder>/frames.jsonl`: one JSON line per flip with, for every thread kind, its CPU time and its wall time by stage, the named waits (GPU tick, queue lock, vkQueueSubmit, mirror, host copies, labels, flips, compiles) with the context they happened in (readback, label, flip, sync…), why each submit left, counters, the null images of bindless tables with their formats, the GPU busy time and, on sampled frames, the GPU time by category with the 5 costliest operations, plus a line marked `"partial":true` every 2 s without a flip that also says where each GPU thread is; the file rotates to `frames.1.jsonl` past 64 MiB (256 MiB with an explicit directory); the emulator writes `flame.svg`, `frames.folded` and a short `report.md` itself every 30 s and at exit, with no Python, and `tools/frame-profile.py <folder>` writes `summary.json` and the full `report.md` and `flame.svg` from the lines. [Profiling](PROFILING.md) says how to read them. `summary.json` includes `rendering.status`: `failed` for skipped operations or null images (including overflow and unpresented frames), `unverified` without presented schema-v3 frames, or `no_failures_observed`; this does not verify image correctness. The report puts this verdict before FPS; `--check` still validates only the schema. Off costs one branch per stage | debug | all | AnyKyty |
| `KYTY_FRAME_PROFILE_GPU_EVERY` | whole number | `30` | Frames between two whose GPU time is split by operation (`gpu.by`, `gpu.top`: a timestamp at each barrier and render pass edge, the time of a segment shared by its dispatches, draws and copies); every other frame only times its command buffers (`gpu_ms`); `0` turns GPU timestamps off | debug | all | AnyKyty |
| `KYTY_FRAME_PROFILE_KEEP` | whole number | `10` | Run folders kept in `_FrameProfile`, this run included; older ones are deleted when the profile starts, oldest first, and so are the oldest past 2 GiB in all; `0` keeps every run. A folder written to in the last minute is never deleted. Does not apply to an explicit `KYTY_FRAME_PROFILE` directory | debug | all | AnyKyty |
| `KYTY_VULKAN_PRECOOK_COMPAT` | `1` enables it | off | Uses the matching Windows presentation and native precook Vulkan profiles. Use the same value for the cook and replay | option | Windows | Architecture v2 |
| `KYTY_VULKAN_VALIDATION` | `0` or `1`, else stops | `0` | Enables the Khronos validation layer | debug | all | Kyty option |
| `KYTY_WARM_MANIFEST` | `1`/`on`, `0`/`off`, or `verify` | `1` | Persists a per-identity warm manifest (`<STEM>.warm-v1-<identity>.bin`) mapping manifest entries to `.compute-v1` binary hashes so repeat launches skip layout creation, `vkGetPipelineKeyKHR`, and `.bin`/`.rec` disk probing for already-compiled non-startup pipelines while spot-checking up to 64 entries per run; `0` disables warm-manifest skips, and `verify` probes every entry against the warm manifest | perf | all | AnyKyty |
| `KYTY_GPU_ASSISTED_VALIDATION` | `0` or `1`, else stops | `0` | GPU-assisted validation; it turns `KYTY_VULKAN_VALIDATION` on | debug | all | Kyty option |
| `KYTY_SHADER_VALIDATION` | `0` or `1`, else stops | `0` | Runs the SPIRV-Tools validator on each recompiled module and logs what it finds | debug | all | Kyty option |
| `KYTY_SPIRV_DEBUG_PRINTF` | `0` or `1`, else stops | `0` | Enables `debugPrintfEXT` in the generated shaders | debug | all | Kyty option |
| `KYTY_CX_OBSERVER` | any value | unset | Counts what dirtied the registers between draws, by first cause | debug | all | Kyty import |
| `KYTY_PERF_OVERLAY` | `0` or `1`, else stops | `0` | Switches Kyty's debug counters on; the overlay that draws them is not built, and `PerformanceOverlayEnabled()` is `false` in the shim | debug | all | Kyty option |
| `KYTY_SUBMIT_STATS` | `1` turns it on, any other value or unset leaves it off | off | Measures host elapsed time around each `vkQueueSubmit` on the graphics queue, the readback queue and the sparse initialization path, and every 10 s prints `[kyty-submit]` lines: per queue the calls, batches, command buffers, signal-only batches (no commands or waits), time in the call (median, p99 and the slowest call with its graphics tick or readback wait tick where applicable, batches, waits and call site) and time waiting for the queue lock; the eight busiest graphics caller locations, each with calls, batches, command buffers, zero-command-buffer calls, signal-only batches and call time, counted by the `Flush`, `Finish`, `Wait` or `Submit` location that made them; per completed frame, including work from an earlier reporting window when a frame spans the boundary, ended at the submission that carries a flip, the graphics calls and the time in the call (median, p99, max); and the breakdown of the slowest frame and of the median frame | debug | all | AnyKyty |
| `KYTY_AB` | `<seconds>:<setting>[+<setting>...]`, else stops | unset | In-run A/B: alternates phase A (the listed settings as the environment sets them) and phase B (the listed settings turned over) at flips, each phase at least `<seconds>` long (1 or more). The execution thread changes them right after a flip's submission, between two submissions. It prints `[kyty-ab]` lines: both arms at the start, each phase's begin and its settled point, and at the end of a phase its settled part: presents, img/s, longest frame, frames of 50 ms or more, with the wall clock. A setting that cannot change while the title runs and a name listed twice stop at start with a message that lists the settings it can change: `KYTY_GENERIC_COMPUTE_VARIANT` (see [Details](#details)). `python3 tools/kyty_ab_report.py <session>` gives each arm | debug | all | AnyKyty |
| `KYTY_AB_SETTLE` | seconds, shorter than the phase, else stops | `2` | Seconds into a phase after which `KYTY_AB` counts it: its settled line, then its presents and img/s until the next phase | debug | all | AnyKyty |
| `KYTY_AB_START` | flip count from 1, or `<n>s`, else stops | `0` | Flip at which `KYTY_AB` starts, or `<n>s` for `<n>` seconds after the first flip | debug | all | AnyKyty |

Build the standalone precooker with `tools/precache/build-precache <build directory>`. The inventory command scans local assets and optionally recovers detached creation records from an already relinked executable.

```sh
tools/precache/precache --binary "$build/precache-tool/kyty_precache" inventory "$assets" "$inventory" --auto-bindings "$executable"
```

The output directory contains the local shader store, creation records, compute recipes, packaged Kyty manifests and a report of unsupported input formats. For a manually verified binding map, pass `--bindings IMAGE MAP`.
Pass `--graphics-bundle ASSET` to also write `graphics-passes.json` from a supported local effect bundle and the supplied relinked images.

The headless driver tool limits simultaneous Vulkan compute requests with `precache driver --jobs N`. It accepts one to six driver slots and reserves two extra manifest workers for smaller jobs. The `compute_lookup` and `compute_create` timing rows show accumulated time waiting for a driver slot and time inside Vulkan. The `compute_driver_peak` line reports peak simultaneous Vulkan compute calls. Create calls can reuse driver-internal data.

Set `KYTY_COMPUTE_DISPATCH_ORIGINS=1` during a compile audit to associate a queued or synchronous compute pipeline request with a command packet. The diagnostic records a matching native emitter return address when the title used an AGC dispatch export. An address of zero means the emitter was unobserved. The trace is logged once per pipeline variant. Caller addresses are available with the combined backend.

```sh
python3 tools/precache/compute_origins.py run.log --recipes compute-recipes.txt --exclude-manifest prepared.kpm --seed additional-programs.txt --report compute-origins.tsv
```

Use the seed with `precache prepare --select`. Excluding a manifest selects missing programs by guest code hash. A program that already appears in that manifest can still need more resource variants. Keep command addresses and derived reports local.

With `KYTY_CAPTURE_QUEUED_PIPELINES` enabled, collect the complete graphics recipes from one or more logs for the same title and version. Pass `--manifest` once per existing manifest to merge its recorded recipes with the captures.

```sh
python3 tools/graphics-precache/collect.py run.log --manifest recorded.kpm --output merged.kpm
```

The collector reports missing dependencies and interrupted captures. Install `merged.kpm` as `_PipelineCache/<title id>_<version>.kpm` alongside the matching `.code` store, then run `kyty_precache` before launching the title. Keep the captured logs and derived cache files local.

The offline bundle inventory reads loose `SGD5` databases with native `sgaProg` records, including aligned databases embedded in a readable archive. It uses the native `xxhash` library for the guest code identities. The shared container layout is described in the [SGD5 format notes](https://github.com/rpatty-dev/PercyStar/blob/main/docs/SGD5-layout.md).

```sh
python3 tools/graphics-precache/bundle.py asset.rpf --reference recorded.kpm --output inventory.json
```

Add `--embedded-image title-executable` to include native effect records stored directly in an executable. The inventory verifies the shader wrappers, stage arrays, pass indices and effect tables before counting an embedded record. The executable can also be inspected on its own by omitting the bundle path.

The optional inventory contains stage hashes, per-pass states and bindings, and the serialized rasterizer, depth/stencil and blend tables. The reference report measures vertex/pixel shader pairing coverage. Pass data alone may leave attachment formats, vertex bindings and resource specializations unresolved. Keep the exported inventory local.

Add `--state-coverage` to compare explicitly selected states on candidate passes with the same vertex/pixel pair. It compares polygon mode, depth clip, alpha-to-coverage, blend enables and write masks against the values serialized by the Kyty manifest. Multiple candidates may disagree, and depth/stencil testing, cull mode and winding are dynamic Vulkan commands. The report gives field-level evidence without establishing pipeline identity. [Serialized fill modes](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_fill_mode)

Add `--resource-coverage` to compare each shader's reflected texture dimensions with the views recorded in the reference manifest. A matching dimension set supports a candidate but supplies neither resource ordering nor numeric classes, view formats or indirect binding information. The optional inventory exports the declared texture dimensions alongside raw resource types, slots and flags. [Serialized resource types](https://github.com/rpatty-dev/PercyStar/blob/main/docs/SGD5-layout.md)

#### Live frame profile window

Every run writes a profile folder (`_FrameProfile/<date>_<time>/` by default; the log says where at start). The live window is not started by default: from the repository root, open that folder with `python tools/frame-live.py "C:\games\_FrameProfile\2026-12-02_10-00-00"` on Windows or `python3 tools/frame-live.py _FrameProfile/<date>_<time>` on Linux, while the title runs or after it. Use Python 3.9 or newer with Tkinter. The python.org Windows installer includes Tcl/Tk, and Debian and Ubuntu provide it in `python3-tk`.

The window reads the profile every half second and follows log rotation. Add `--pid <process-id>` to close it when the title process exits. RAM is the process working set on Windows and the resident set on Linux. Windows also reports private committed memory.

### AnyPS5 settings that an AnyKyty session also reads

The window, the flip and vblank pacing, the guest memory and the thread priority of the presenter are AnyPS5's, so their `ANYPS5_*` and `APS5_*` settings apply with the Kyty backend. Each has its row in [ENVIRONMENT](ENVIRONMENT.md); this table says what it does here. Settings read only by AnyPS5's own GPU driver (`core/libs/prx/libSceAgcDriver/Execution/`, which this build does not compile) have no effect: `ANYPS5_PRESENT_MODE` is replaced by `KYTY_PRESENT_MODE`. `ANYPS5_GPU` is read by this build too.

| Variable | Values | Default | Effect with the Kyty backend | Category | Platform | Origin |
|---|---|---|---|---|---|---|
| `ANYPS5_VBLANK_HZ` | whole number, 30 to 360, else stops | unset | Vblank rate; unset or empty takes `KYTY_VBLANK_FREQUENCY`, and the value also becomes Kyty's vblank frequency, so `ANYPS5_VBLANK_HZ=240` lifts the 60 FPS cap of titles that pace on vblank | option | all | `bffccd0fbf` |
| `APS5_UNPACED_FLIPS` | `0`, `1` or empty, else stops | `0` | Benchmark aid: each flip completes once presented, not at the next vblank, so a title that renders faster than the vblank presents as fast as it can; set `KYTY_PRESENT_MODE=Immediate` or `Mailbox` too to present above the display's rate | debug | all | `b3691289ef` |
| `ANYPS5_GPU` | part of a Vulkan device name, any case; empty counts as unset | unset | Runs on the first device whose name contains the text and that the renderer accepts; it wins over the headset's device. Unset, the renderer picks a discrete GPU when it has one. A text that matches no device stops the game with a message that lists the devices; a match the renderer rejects stops it with the reasons. It replaces `KYTY_GPU`, an index that is no longer read | option | all | AnyPS5 |
| `ANYPS5_KYTY_PRESTART` | `0` or `1`, empty counts as unset, else stops | `1` | Starts the Kyty GPU on a host thread as soon as the video output is created; `0` starts it after the window exists | perf | all | `e465445589` |
| `ANYPS5_KYTY_SPARSE_READS` | `0` or `1`, empty counts as unset, else stops | `1` | The Kyty GPU asks the memory files where the data of a 64 KiB or larger range is (`SEEK_DATA`) and writes zeros for the never-written parts without touching them; `0` reads every byte | perf | Linux | `21c1eae177` |
| `APS5_NO_DIRECT_GUEST_COPY` | presence | unset | On Linux x86-64 the checked guest copies read with plain loads whose faults the signal handlers turn into a failed copy; set, every checked read is a `process_vm_readv` system call again | debug | Linux | `004c1c4ede` |
| `ANYPS5_FULLSCREEN` | `0`, `1`, `windowed`, `borderless` | `windowed` | Opens the display window fullscreen at the desktop resolution; the window AnyKyty presents into is AnyPS5's, so this replaces `KYTY_FULLSCREEN` | option | all | AnyPS5 |
| `ANYPS5_DISPLAY_INDEX` | index of a connected display, else stops | `0` | Display that the window opens on | option | all | AnyPS5 |
| `ANYPS5_WINDOW_SIZE` | `<width>x<height>`, each side from 1 to 16384, else ignored with a warning | 60 % of the display | Size the display window opens at; the render and output resolutions do not change | option | all | AnyPS5 |
| `ANYPS5_FPS_LIMIT` | 0.5 to 1000000 with at most three decimals, else stops | `0` (no limit) | Most frames per second the flips present | option | all | AnyPS5 |
| `APS5_OUTPUT_RESOLUTION` | `<width>x<height>`, else the output status calls throw | unset: follows the display | Output resolution `sceVideoOutGetOutputStatus` reports to the title, 2160p class from 2560 by 1440 in both directions and 1080p class otherwise, with `sceVideoOutGetResolutionStatus` at 1920x1080 or 3840x2160 to match; it does not change the render size | option | all | AnyPS5 |
| `ANYPS5_VIDEO_OUT_MAX_WIDTH`, `ANYPS5_VIDEO_OUT_MAX_HEIGHT` | positive integers, else output-mode queries throw | unset | Host display hint: set below 3840 (width) or 2160 (height), an output mode that AnyPS5 does not know is reported as unsupported, so that the title falls back to the host resolution | option | all | AnyPS5 |
| `ANYPS5_UPSCALE` | `fsr`, `cmaa2`, `rcas`, unset or empty, else stops | unset | Scales the presentation with FSR 1 (EASU and RCAS) when the window is larger than the display buffer, applies Intel CMAA2 morphological anti-aliasing under `cmaa2` at 1:1, or 1:1 native RCAS under `rcas`; unset or empty keeps the bilinear blit | option | all | AnyPS5 |
| `ANYPS5_FSR_SHARPNESS` | number, 0.0 to 2.0, else stops | `0.2` | RCAS sharpness in stops under `ANYPS5_UPSCALE=fsr` or `rcas`, from 0.0 (sharpest) to 2.0 (weakest) | option | all | AnyPS5 |
| `APS5_SYNC_FLIP` | presence | unset | Debug aid: the flip worker waits until the presenter is done with each flip | debug | all | AnyPS5 |
| `APS5_THREAD_PRIORITY` | `off`, `high`, `rt` | `off` | Raises the presenter thread above the title's threads; Kyty's own stage threads are always raised, which only happens on Windows | perf | all | `a9c132a629` |
| `APS5_THREAD_NICE`, `APS5_THREAD_RT`, `APS5_THREAD_RTTIME_US` | see [ENVIRONMENT](ENVIRONMENT.md) | see there | Tune that raised priority on Linux | perf | Linux | `a9c132a629` |

### Details

The settings below change how a part of the driver works, so each has its reasoning and measurements here; the tables above say what to set.

KytyPS5's log (`LOGF`) is silent by default; `KYTY_PRINTF_DIRECTION=Console` sends it to stderr, beside AnyPS5's own lines.

GPU stage threads: KytyPS5 places them only on Windows, on logical CPUs `{4, 6, 8, 10, 2}` whatever the CPU (it counts
SMT siblings as adjacent logical processors, and its core reservation uses Windows CPU sets). Under `ANYPS5_KYTY`, with
`KYTY_GPU_THREAD_CPUS` unset or empty, each stage thread (command processor, execution, recording, resolve, host copy)
stays within the logical CPUs that share the largest last-level cache, intersected with its current affinity. On Linux
(`/sys/devices/system/cpu`; on a Ryzen 9 7950X3D, CPUs 0-7 and 16-23, the 3D V-Cache CCD) it keeps to that whole set. On
Windows (`GetLogicalProcessorInformationEx`, `RelationCache` and `RelationProcessorCore`, within the thread's processor
group) each stage is pinned to one logical CPU of its own core in that set: performance cores first (highest
`EfficiencyClass`), the core holding CPU 0 last, never two stages on SMT siblings of one core. With fewer such cores than
stages, the threads keep to the whole set instead. No core is reserved, and the threads a stage creates afterwards
inherit its CPUs. Measured on Subnautica (Linux): +7 % to +22 % frames per second, 25-35 % less CPU time per draw on each
stage (`notes/au-dela-p4-placement.md`). On an i9-11900H (one L3), leaving the stages free over all CPUs cost 2.4 % in
Ghost of Yōtei against pinning them to separate cores, hence the per-core pinning on Windows. `KYTY_GPU_THREAD_CPUS=off` turns it off. An explicit list pins each stage to that
logical CPU: on Linux without core reservation, so threads a stage creates afterwards inherit its CPU; on Windows with
KytyPS5's core reservation, and a listed CPU the machine does not have stops with a message naming the variable.

Images the game reads after the GPU writes them: KytyPS5 copies a GPU-written linear image back to guest memory at the
next suspend point. A game that waits for the label of a `RELEASE_MEM` with GL2
write-back and then reads the image reads stale memory: in TCG Card Shop Simulator (PPSA36301) a 64×64 RGBA32F image is
read that way and the street stays almost black. Under `ANYPS5_KYTY`, the write-back half of that setting is on by
default: at each `ACQUIRE_MEM` or `RELEASE_MEM` with GL2 write-back and at each flip, the images already queued for
readback are copied back, and their pages stay read-protected until the copy lands. No other image is copied: the copy
of every storage image on its first write is not done. `KYTY_WRITE_BACK_IMAGES=0`
restores KytyPS5's behaviour; any value other than empty, `0` or `1` stops the emulator with a message naming the
variable.

Readback of tiled images: KytyPS5 copies a GPU-written tiled image back to guest memory
(`TextureCache::DownloadImageMemory`; under VRAM pressure, the texture cache's garbage collector does it for each image
it evicts) by retiling it with a compute shader straight into the host-visible readback buffer. The shader writes in
tiled order, a few bytes at a time across PCIe: about 0.75 s for a 3840×2160 render target on an RTX 4080 SUPER, while
the game waits. Under `ANYPS5_KYTY`, when the readback buffer is not device-local, `TileManager` copies the readback
range into its device-local scratch buffer, tiles there, and copies the range back with one `vkCmdCopyBuffer`; the bytes
the shader does not write keep the guest value they had, as before. If the scratch buffer is not device-local either,
the shader writes to the readback buffer as before. Stray with 8 GiB of the 16 GiB held by another process: worst frame
5.46 s → 0.57 s, readbacks over 100 ms 9 → 0; with a second Stray on the GPU: 6.74 s → 0.67 s; the same images
(`notes/kyty-tile-via-vram.md`). `KYTY_TILE_VIA_VRAM=0` restores KytyPS5's behaviour; any value other than empty, `0` or
`1` stops the emulator with a message naming the variable.

Image readbacks write only the bytes the GPU produced: `TextureCache::DownloadImageMemory` reads the image's whole guest
footprint when it records the readback, tiles the image into that copy, and KytyPS5 then writes the whole footprint back
when the GPU is done. Every byte the game, or the write-back of another image, changed in between is put back to the old
read: block padding, an unused tail block, mips and slices the GPU never wrote, memory reused for other data. The console
writes only the texels a command produces (`notes/re-overwrite-audit.md`). Under `ANYPS5_KYTY` the readback keeps the bytes
it read, and when the GPU is done it rereads guest memory and writes, in 64-byte steps, only the bytes where the GPU result
differs from the first read and guest memory still holds that read; it skips the rest and reports
`image write-back kept bytes the game wrote after the read` when it left a byte the game changed. Cost: one copy of the
footprint when the readback is recorded and one read and compare when it lands, with reused host buffers. Both
`KYTY_TILE_VIA_VRAM` paths go through it (`notes/tile-via-vram.md`, issues #30 and #108). `KYTY_COMPARE_WRITE_BACK=0`
restores KytyPS5's behaviour; any value other than empty, `0` or `1` stops the emulator with a message naming the variable.

Guest flips: KytyPS5 completes a flip (`VideoOutDriver::CompleteFlip`, which makes the request ready for presentation;
the title's flip event follows) on its priority thread, once the GPU has finished the command buffer that holds the
presentation copy. The title then waits for the end of the GPU's work before it submits its next frame. Under
`ANYPS5_KYTY`, `CommandScheduler::DeferFlipCompletion` completes the flip on a thread of its own, outside the
scheduler's locks, once that command buffer has been submitted to the Vulkan queue and the GPU has finished the command
buffer of the previous flip, with the priority operations queued before it. The present blit is submitted after the copy
on the same queue and its barrier waits for the copy, so the presented image does not change; the title's next frame
overlaps the end of the GPU's work on this one, with at most two frames in flight. The display buffer the flip frees is
the one shown before, whose copy the GPU has finished, and a title that renders into a display buffer first waits for it
on the GPU (rendering wait packet). Measured on Subnautica, in two sessions of 17 paired periods of 10 s: +1.7 % and
+4.8 % frames per second, the same images (`notes/au-dela-p9-bascule.md`). `KYTY_EARLY_FLIP=0` restores KytyPS5's behaviour; any value other than empty, `0` or
`1` stops the emulator with a message naming the variable.

Idle submit and the walk's page reads: on an open-world AAA title at 4K with native ray tracing, the GPU is idle about
5 ms of a 19 ms frame, in some 40 gaps between command buffers. Most gaps open while the execution thread builds the next
command buffer: early in the frame it builds compute work more slowly than the GPU runs it, and about nine times a frame it
waited for the GPU to finish all its work. Those waits came from the shader resource table walk: it read descriptor tables
that share a 16 KiB page with data shaders write through device addresses, the write bitmap marks the whole page, the walk's
load faulted, and the fault handler copied the page back after the GPU finished everything. A probe that compared the bytes
before and after each such copy found them unchanged in every read in game; reading around page marks without the copy
removed those waits, but left the pages protected, so every later load of the walk and of the resolve thread faulted, and
the frame rate dropped by 5 %: that path was not kept. Two smaller changes were. The shim installs the walk's
guest-memory provider (`SetSrtWalkerGuestMemory`), which the import carried but nothing installed: on the execution thread a
load from a page that may fault goes through the same around-GPU-writes read as the fault handler, without the signal, and a
load it cannot serve still faults. The execution thread submits the open command buffer after a draw or a dispatch when the GPU
has finished everything else, so it starts on the new work while the execution thread goes on; while the GPU still runs, it
reads the semaphore value the scheduler already knows and asks the driver at most once every 25 µs. Measured with the
setting switched every 10 s inside one session (14 periods in game, neighbouring periods compared), on the open-world title:
+1.6 % frames per second for the walk's provider, +4.1 % for the idle submit (from 47 to 60 submissions a frame); on Stray,
whose execution thread is the wall, both within ±1 % (the idle submit takes it from 114 to 181 submissions a frame). Same
images. Neither change has a switch since these measurements (the idle submit was `KYTY_IDLE_SUBMIT`, `820414454e`).

Guest write faults: a guest thread's write fault takes the lock of its 4 MiB tracking region once, to note the fault, open
the block or mark the page written by the CPU, instead of once to note it and once more to mark the page; a fault on a page
the tracking already sees written by the CPU and not by the GPU (and, in a marked block, on a block already open, or the
rest of the block the locked path would mark) takes no lock at all: another watcher, or another thread that opened the page
first, made it fault; it still advances the CPU write epochs of the region and marks the region for device address reads.
Pages the GPU wrote keep the readback path. `[kyty-write-blocks]` counts the faults that found their page already open and
the faults in command memory that an image or table also watched; `[kyty-locks]` sums up every 10 s the contended
acquisitions of the tracking regions, the page manager regions, the texture cache and the other `TrackingSpinLock`s and the
time spent waiting for them. Its switch, `KYTY_WRITE_FAULT_FAST_PATH`, was removed after an in-run A/B on an open-world
title: equal frame rate (139.15 against 139.27 img/s), contended acquisitions 307 against 551 every 10 s.

Write fault blocks: the command processor marks the 64 KiB blocks of every submission and indirect buffer it reads, and
`libSceAgc` marks the whole segment of a command buffer it writes packets into (packets fill it upwards, embedded data
downwards from its end), in lock-free tables the fault handler reads, cleared when the memory is unmapped or freed. A guest
thread's write fault on a page the GPU did not write, in a marked block, marks every page of the block that the GPU did not
write as written by the CPU, with one protection change, instead of the faulted page alone: a command buffer the guest fills
page by page, in either direction, faults once until its next upload instead of once per page. Faults outside marked blocks
keep the page path. `[kyty-write-blocks]` sums up every 10 s the faults, the blocks opened, the clean pages marked with them,
the buffer upload bytes, the faults by owner (first match: a command buffer the command processor read, elsewhere in a
command buffer segment, a block with a page the GPU wrote, an image or texture, a buffer of the cache, other), the bytes of
opened pages handed to uploads, the uploads of buffers the GPU writes, the copies made again because the guest wrote a page
during the copy, and the uploads that kept the tracking region locks through the copy. Its switch, `KYTY_WRITE_FAULT_BLOCKS`,
was set to `0` by testers while the blocks also covered memory other than command buffers, which cost the game's threads;
`da2947c57d` keeps the blocks to command memory, and the switch was removed since a fix keeps no switch.

Image tables in the image heap: a sampled-float bindless texture table (an array of 32-byte image descriptors in memory)
is served through the image heap, which mirrors the table memory, so the shader and pipeline layout no longer depend on how
many textures the table holds; a table the heap cannot serve is bound as a per-draw descriptor array whose capacity is baked
into the shader, which rebuilds the shader when the table grows past a power of two. Kyty's option `KYTY_IMAGE_TABLE_HEAP=0`
bound every table that way; testers set it while the heap stopped a title on a texture without a tiled block layout, which `8de3821d41`
fixed, and the option was removed since a fix keeps no switch.

Stencil fills: a buffer fill of a stencil plane becomes a clear of the depth image's stencil aspect only while that aspect
holds the plane; a fill of another plane runs as the game's own fill, so it no longer wipes the plane the depth image holds.
This fixed the water of a title (#103); it had a switch, `KYTY_FIX_STENCIL_FILL_HELD_PLANE`, removed since a fix keeps no
switch.

Flattened SRT words left to the execution thread: an SRT walk done ahead of execution on the resolve thread does not stop at
a load from a page holding GPU-written bytes when the walker uses the loaded dword only as a flattened SRT word. The walk
records the address and the slot, and the execution thread fills the word when it takes the resolution, as it already does
for every flattened SRT word read ahead: a draw reads it on the CPU, a dispatch copies GPU-written bytes on the GPU in
command order unless the renderer also reads that slot on the CPU (address bases, device-address read spans, any ray query
program), which it then reads on the CPU. Native XPR relocation does not take a resolution with such words. A
`[kyty-flat-defer]` line counts these resolutions every 10 s. Measured by an in-run A/B on a title at 12 img/s: +2.0 %
(+0.17 img/s with drift cancelled, standard error 0.20, same scene); a check mode then compared 714,094 deferred
resolutions of that title with full ones without a mismatch, and Stray deferred none. The setting and its check mode were
removed after these measurements. The idea of GPU-read SRT words is Erlou's (Kyty `740ce47c`).

Suspend points: KytyPS5 makes `sceAgcSuspendPoint` (`GuestGpu::SuspendPoint`) acquire a binary semaphore that its
priority thread releases once the GPU has finished the work queued before the previous suspend point, so a title can
never queue work more than one suspend point ahead of the GPU. On the console, and in the AnyPS5 driver
(`Driver::SuspendPoint`), a suspend point only marks a place where the system may suspend the title, and it returns at
once. Under `ANYPS5_KYTY` the semaphore counts up to `KYTY_SUSPEND_POINT_DEPTH` suspend points in flight, 8 by default,
and a suspend point that follows a flip also waits until the GPU has finished the work before the previous such suspend
point, so a title never runs more than one frame ahead of the GPU: the AnyPS5 driver keeps the same bound by holding a
submission that carries a flip until the earlier flip's work is done. Balatro calls it once a frame, after a submission
that ends with a flip, and has no other fence before it rewrites its transient vertex memory: with eight frames in flight
it rewrote vertex buffer tables the command processor had not read yet, and stopped at launch on a vertex buffer
descriptor with `ADD_TID` set (`notes/balatro-regression.md`). Stray calls it after each
submission, about five times a frame: with one in flight it could not submit a frame before the GPU had finished the
previous one, and the stages sat idle for the GPU's tail every frame. The depth has to cover a whole frame of suspend
points: on Stray at 4,240 draws a frame, depths 1, 4, 8 and 16 give 56.2, 56.5, 71.6 and 71.9 frames per second, the same
images; Subnautica gives 208.6 and 212.7 at depths 1 and 8 (`notes/stray-perf-cpu.md`). `KYTY_SUSPEND_POINT_DEPTH=1`
restores KytyPS5's behaviour; a value outside 1 to 64 stops the emulator with a message naming the variable.

Each end-of-pipe label is published on the priority completion queue of its own command buffer. Occlusion dumps and labels become visible in submission order across queues. A reference-clock request closes its command buffer so its callback samples the requested boundary. A later host write or PM4 decision that overlaps a pending label observes its producer first.

With `KYTY_LABELS_AROUND_GPU_WRITES=1` (the default), a 32-bit or 64-bit immediate-value label on a GPU-written page
uses the GPU mirror when the range supports it. The execute thread drains before writing labels the mirror cannot
accept, before writing labels on GPU-written pages with `KYTY_LABELS_AROUND_GPU_WRITES=0`, and before sampling
reference-clock labels on those pages. The drain waits for the producer and its priority completion operations.
A synchronous write reconciles the GPU-written page with guest memory before storing the label.

The `[kyty-labels]` line counts GPU-ordered writes and drains. The following `[kyty-label-drains]` line reports label
counts by route and drain reason, the number of distinct addresses, and drain waits in eight duration ranges.

Blocked waits on deferred writes: KytyPS5's command processor submits the open command buffer after a pass over a
submission that made progress, but not after one that yields to another queue, nor when a queue resumes straight into a
wait that still fails. If the value that queue waits for is a deferred write recorded into the open command buffer, and
no other submission comes, nothing submits that buffer and the title hangs. Under `ANYPS5_KYTY`, a queue that blocks
without progress on a range with a pending deferred write submits the open command buffer, and submits it again only when
a newer deferred write lands on that range while it still waits. Deferring the
labels of every queue makes the case more likely in titles without occlusion queries.

`m_program_lock`, the spin lock of `graphics/host_gpu/renderer/pipeline/pipelineCache.cpp` that guards the program
cache, has a narrower scope than upstream's in this build (`programLock.cpp`). The resolve thread always runs upstream's
unlocked ahead mode, which upstream only uses with its resolve helper thread, and the execute thread releases the lock
while it materializes the resources of a cached program, which can wait for the GPU when it reads GPU-written buffers.
A waiter spins briefly, then yields. `KYTY_PROGRAM_LOCK`, `KYTY_LOCK_STATS` and `KYTY_LOCK_STATS_PERIOD` are read once.

KytyPS5's `native_rt` is off by default and its launcher's recommended settings turn it on; under `ANYPS5_KYTY` the
shim turns it on unless `KYTY_NATIVE_RT=0`, and Kyty enables the ray query extensions only on a device that has them.
Once the device exists, `KytyShim::ReportNativeRayTracing()` prints one `[kyty] native ray tracing` line on stderr:
on, off by `KYTY_NATIVE_RT=0`, or unavailable with the missing extension or feature named, in which case ray tracing
runs emulated as with `0`; with `KYTY_NATIVE_RT=1` that last case stops the emulator instead. `KYTY_RT_STATS` takes
effect whenever native ray tracing is on, and so does `KYTY_RT_ORACLE`, which adds a `[kyty] BVH intersections of … answer
from host ray queries` line and selects a traversal strategy for shaders with BVH intersections. Statistics use a runtime flag in the fault buffer and share the same compiled shaders. `KYTY_RT_ARENA_MB` (MiB) replaces the limit of the memory the native BLASes
take, a quarter of the largest device-local heap clamped to 512 MiB to 4 GiB; it is read by
`graphics/host_gpu/renderer/rayTracingSlots.cpp`.

With native ray tracing on, a BVH intersection that neither a form nor a host ray query serves runs empty: its box
nodes have no child, so the walk ends and its rays miss, while its triangle test stays exact. The program logs one
`[RT] cs 0x…: N of M BVH intersections run empty` line per session, its `[RT]` summaries count its dispatches, and with
`KYTY_RT_CHECK` it gets an `empty` row in `<title>.rt`. A pixel shader's BVH walk without bit 8 of `KYTY_RT_ORACLE`
stays emulated (`[RT] ps 0x…: pixel walk kept on the guest traversal`), and so do the lanes a form site leaves to the
guest walk for a leaf test the host does not run (`[RT] cs 0x…: site N leaves … lanes to the guest walk`). The emulated walk serves every BVH walk only
with `KYTY_NATIVE_RT=0` or on a GPU without ray queries, and the reference variant of `KYTY_RT_CHECK`. A host TLAS
walk that finds BLASes the host has not built yet, TLAS memory it has not cached yet or a full host structure still
publishes its context: the rays of that dispatch miss what it left out, and the `[RT]` summary counts these walks and
the instances they left out. `kyty_rt_probe` (a target of every `kyty` build, written to `build/tests/`; build it with `cmake --build build --target kyty_rt_probe`) recompiles such a shader offline, from its raw machine code, as the driver does with native ray tracing on:
`kyty_rt_probe [--wave 32|64] [--group X Y Z] [--scratch dwords] [--lds dwords] [--dump] [--spirv out.spv] <shader.bin>...`
prints, per file, its BVH intersections, how many of them trace with ray queries, and the TLAS source and instance
record layout derived for them, and exits with 0 only when every intersection does. `--dump` adds the IR, `--off`
compiles as with `KYTY_NATIVE_RT=0`, `--oracle 0-15` as with `KYTY_RT_ORACLE`, and
`--subgroup 32` translates a wave of 64 for a GPU with subgroups of 32, as the driver does there, `--robust` emits as for a device
with `robustBufferAccess2` and a storage access alignment of 1 (no explicit bounds checks on storage buffers, as the driver emits
on such a device). `--stats` remains accepted for compatibility. `--stage pixel` translates a
pixel shader (`--inputs N` interpolated inputs, 8 by default) instead of a compute one; the line then ends with
`oracle=N lane=M empty=E`, the intersections that answer from a host ray query, those of them that do it lane by lane,
and those that run empty.

To probe directly from the game's local pipeline manifest code cache, use
`kyty_rt_probe --cache _PipelineCache/<title>_<version>.code --hash 0x<shader-hash>`.
Use the compute shader hash from the log. The probe verifies the selected record and reads the cache without
writing to it. Supply `--wave`, `--group` and the other shader settings as needed. The cache stores the program bytes.

To list every ray tracing program of a game at once, use
`kyty_rt_probe --cache _PipelineCache/<title>_<version>.code --all`. The probe indexes the code cache, reads the manifest beside it
(`<title>_<version>.kpm`, and `<title>_<version>.shared.kpm` when it exists; `--kpm <file>` names another one) and translates, as
the driver does at start, each module whose code has `image_bvh_intersect_ray` instructions, with the stage, wave size, workgroup
size, LDS and scratch the record holds. A program the game registered but no manifest record names is translated as a compute shader
with a default 8x8x1 workgroup, 8192 LDS dwords and 16384 scratch dwords (`source=code`). The probe infers the wave size from scalar
writes to the execution mask and tries both sizes when the evidence is ambiguous or absent. A graphics shader with BVH instructions and
no record is listed as `no_record`. Nothing is written, and stderr stays empty. The options that depend on
the GPU are `--subgroup 32|64` (the host subgroup size; 32 by default), `--lds-limit <bytes>` (49152 by default) and `--oracle`
(the value of `KYTY_RT_ORACLE`; 1, the default of the build, here), `--no-emulation` translates as `KYTY_RT_EMULATION=0` does
(a `note` line says so, and an intersection no native query serves counts as `empty`), `--no-validate` skips the SPIR-V
validation, and `--version` prints the commit of the build. The output has one line per program, `key=value` pairs after the hash:

```text
rt-survey 1 build=<commit> oracle=1 subgroup=32 lds_limit=49152
note <text>
program <hash> [back=<hash>] stage=cs wave=64 group=8,8,1 lds=0 scratch=0 modules=3 source=manifest status=ok bvh=12 native=0 oracle=12 lane=0 empty=0 emulated=0 spirv=valid
summary records=N manifest_modules=N manifest_skipped=N code_only=N programs=N intersections=N code_only_wave_known=N missing_code=N unreadable=N undecodable=N truncated=0 seconds=S
```

`bvh` is the number of BVH intersections left in the translated program, and `native`, `oracle`, `lane`, `empty` and `emulated`
split it: served by a recognized walk form, answered by a host ray query for the whole wave, answered by one lane at a time,
run empty (the rays miss), and left to the guest walk. `status` is `ok`, `calls` or `callable` (the program calls functions whose
code is only in the game's memory), `spec_mismatch` (no record of the program fits its resources), `stop` (the translator
stopped; `phase` and a `stop` text, scrubbed of hashes and paths, say where) or `no_record`. `spirv` is `valid`, `invalid`
(Vulkan 1.3 validation with the driver's options) or `none`. `missing_code` counts the manifest modules whose code the cache does not
hold, `undecodable` the programs the decoder stopped on, and `truncated` is 1 when the cache ends in a half-written record. The exit
code is 0 when the survey ran, 2 when the cache cannot be read and 64 for a wrong command line.
`code_only_wave_known` counts code-only RT compute programs for which the probe inferred a wave size.
[`tools/rt_survey.py`](../../tools/rt_survey.py) runs the probe and writes the report that players attach to the survey issue; see
[the ray tracing survey](../user/ANYKYTY.md#ray-tracing-survey).

Compute loop guard (always on, no setting): every structured loop of a compute program gets an iteration counter, and a lane leaves the loop once it has completed 1048576 iterations and the loop would still go on; the natural exit test of the loop is always evaluated first, so a loop that ends on its own within that count runs exactly as before. A conditional back edge gets the bound in its condition (at most 1048576 complete iterations). An unconditional one leaves through the first exit reached on every iteration, tested against the iterations completed before it (the part of the body before that exit runs once more than the rest, as it would at a natural exit), or becomes a conditional branch to the loop merge when no value of the loop body is used after the loop and every live merge value is known on that new edge: the value all the other exits give it, defined before the loop or in a block that dominates the back edge (dead merge values get a zero of their type). A guest wave keeps its control flow uniform, so all its lanes, and both halves of a wave64 split across subgroups, leave at the same iteration; waves of one workgroup do not, so in a program whose workgroup holds several waves and that uses a workgroup barrier, a loop from which a barrier can be reached (inside it or after it) is left unguarded, as a wave leaving early could otherwise miss a rendezvous the other waves wait at. Loops the empty walk bound of `KYTY_RT_EMULATION=0` already limits are not guarded a second time. Other loops, and programs that fall back to the unstructured dispatcher, stay unguarded; the compile log counts them (`loop guard: ... left unguarded`) and writes one line per loop with its header block and the reason. A lane that leaves through the guard adds to the program's entry in the hack marks of the fault buffer (both guest lanes of a host invocation in wave64 lane pairs count), which the program then binds; the readback request stays pending until a copy of the marks is recorded, so the periodic readback writes one `[HACK] compute loop left by the loop guard` line per shader with the count of guest lanes, even after a single guarded dispatch. The bound stops loops that run on data an earlier, skipped or broken step never wrote, which otherwise hold the GPU until the driver resets it (NVIDIA Xid 109); 1048576 sequential iterations of one lane already take several milliseconds, far beyond the frame budget of any loop that ends on its own.

Fallbacks instead of stops (`KYTY_FALLBACKS`, on by default on Linux, off by default on Windows): KytyPS5 stops the emulator (`EXIT`, `EXIT_IF`,
`EXIT_NOT_IMPLEMENTED`) on anything it does not handle. Where the stop concerns one draw or one dispatch and nothing else
depends on it, the build skips that draw or dispatch instead and writes one `[HACK]` line the first time per shader,
naming the stop and its source line: a shader the recompiler cannot decode, translate or emit, and a shader stage whose
inputs cannot be prepared. A failed shader is remembered (the whole program when no variant of it ever compiled,
otherwise that variant), so it is not translated again for each draw; the other variants of the program keep drawing.
A background compile that stops is dropped, and the draw compiles it again. Work done ahead of execution is never
required, so its stops are caught whatever `KYTY_FALLBACKS` says: a compile
queued by the resolution ahead or by a pipeline chain, and the preparation of a shader stage ahead. A compile ahead that
stops is kept for its variant (its resources and push data) and never tried again ahead; the execution thread
compiles what its draw needs as before, so a stop it hits itself still follows `KYTY_FALLBACKS`. A variant whose buffer
descriptors no program of its stage compiles (`ADD_TID` outside compute, a reserved `dst_sel`) is refused before
compiling and kept the same way, and a program with 64 failed variants is no longer compiled ahead. In a build without
C++ exceptions, where a stop cannot be caught, a variant of a resolution ahead that left a GPU-produced load unread is
not compiled ahead.
`[kyty-spec-compile]` counts these compiles every 10 s while they change. A pipeline manifest record that stops while
it is replayed is dropped, as with exceptions enabled. The command processor ignores a write to a register it does not
know (direct `SET_*_REG` packets and indirect register lists) and a GPU event type it does not know, with one `[HACK]`
line per register or event; the packet lengths come from the headers, so the rest of the stream is read as before. The
unknown registers are entries of the register tables, so the loops that apply known registers are unchanged. A fallback
only replaces a stop: nothing changes for a shader that compiles or a register Kyty knows. `KYTY_FALLBACKS=0` restores
every stop, except a write of 0 to context register `0x24a`, which Kyty already ignored in indirect lists and now also
ignores in a direct `SET_CONTEXT_REG`.

`CONTEXT_CONTROL` (PM4 opcode `0x28`) with register loading and shadowing off is accepted as the no-op it is on the
console; with either on, it still stops with the two control words.

Blending into 11_11_10 UNorm color targets: KytyPS5 writes a format 30 target through its R32_UINT backing, the pixel
shader packing the three channels, so the host cannot blend it and pipeline creation stops on any enabled blend. Under
`ANYPS5_KYTY` a replace blend (ONE, ZERO, ADD) is a plain export. Any other blend, and a write mask that leaves a
channel out, is done by the pixel shader: the draw binds the target as an R32_UINT storage image instead of an
attachment, and after the shader's own code, inside a fragment shader interlock critical section
(`PixelInterlockOrderedEXT`, so overlapping fragments of one draw merge in primitive order), the shader reads the stored
word and decodes each field as k / (2^n - 1). It clamps the source color and alpha to [0, 1] when
`CB_COLOR_INFO.BLEND_CLAMP` is set (NaN to 0), evaluates the color equation in fp32 without contraction, with a
destination alpha of 1 and MIN and MAX ignoring the factors as in Vulkan, clamps the result to [0, 1] and encodes it
with the target's `ROUND_MODE` (truncate, or round half up) as the plain export does, keeps the fields the write mask
leaves out, and stores the word. Such a shader runs with early fragment tests, and each such draw gets a render pass
instance of its own. Constant and second-source factors, multisampled, layered and volume targets, devices without
`fragmentShaderPixelInterlock`, pixel shaders that export depth or coverage or use alpha to mask, a shader that kills
pixels under late tests of a draw that writes depth or stencil, a shader that writes memory under late tests, and a
target that the draw also reads as a shader resource stop the emulator with the reason. The console's blend precision
and rounding for this format are not measured; `kyty_shim_packed_unorm_blend` runs the emitted blend arithmetic on each
Vulkan device of the host and compares every result bit for bit with a CPU model of the same arithmetic, out-of-range
and NaN sources included.

In-run A/B (`KYTY_AB`): one session gives both arms on the same scene, where two sessions, one per arm, never play the same
scene. The phases follow `APS5_AB` (same syntax, same `_SETTLE` and `_START`); phase B turns over every listed setting. A
setting can be listed only when it is read at its point of use from an atomic flag (a relaxed load, as cheap as the
static value it replaces) and when its two values may follow each other between two submissions while the other threads
keep running: each use reads it once, and work done under one value stays right under the other. The settings it can
change:

- `KYTY_GENERIC_COMPUTE_VARIANT`: read where a dispatch picks its module and where a build widens a shape; a dispatch that
  sees it change between two of its reads takes the path of the off value. Its effect belongs to the first time a shape
  is seen: a shape served on a wider module while it is on gets its own module compiled in the background, and a shape
  compiled while it is off stays built. Once the scene's shapes are known, both arms run the same modules; only the shapes
  first met during a phase differ, which its longest frame and its frames of 50 ms or more show. Compare its arms from a
  cold shader store, from the start of the game, not in a scene played before.

Refused, with every name not listed above. A setting that changes how shaders are compiled cannot follow a flip: the
modules already built keep their form, and the shader store records the profile once per session, so a phase would mix
both forms and store them under one profile. A setting read on the command processor thread cannot follow a flip of the
execution thread either: that thread reads several submissions ahead of execution, so its work for the next frame would already be
done under the old value.

`python3 tools/kyty_ab_report.py <planb/runs/<name> or a log>` reads the `[kyty-ab]` lines and, from a session folder,
`vkcount.log`, `threads.jsonl` and `phases.jsonl`. It keeps the phases whose settled part starts after the session's
`measure` step (`--from`), sets aside a phase in which a `threads.jsonl` window has a CPU-weighted wait above 10 %
(`--wait-max`: a disturbed window, where threads wait to run), leaves `--skip` more seconds out of each settled part,
and prints per arm the mean and standard deviation of img/s, the vkcount img/s and draws per image (more than 10 % apart
and the scenes do not compare), the longest frame, B − A and the difference of each B phase with the mean of its two A
neighbours, which cancels a linear drift, and the mean of each number of every periodic `[kyty-*] summary` line that
lies wholly inside a kept settled part, as `A|B`. `--json` writes the same in a file.

### Adding a setting

A pull request that makes the code under `core/` read a new `KYTY_*` name adds its row to the tables above, with its default taken from the code, and its name to the list in `core/libs/prx/libSceAgcDriver/KytyShim/src/Settings.cpp`; one that stops reading a name removes both. `python3 tools/check_kyty_settings.py` lists what is missing or stale; the `conventions` job of [the AnyKyty workflow](../../.github/workflows/anykyty.yml) runs it. A new `ANYPS5_*` or `APS5_*` name also needs its row in [ENVIRONMENT](ENVIRONMENT.md).
