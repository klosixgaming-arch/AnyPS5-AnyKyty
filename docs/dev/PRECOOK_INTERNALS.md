# Precook internals

How the precook pipeline works, for someone who changes it or has to explain a miss. The step-by-step guide for users is [PRECOOK.md](../user/PRECOOK.md); this page is the model behind it.

The goal is that a title started for the first time compiles nothing while it runs: no shader translation, no driver pipeline compilation, no wait on either. What a precook cannot cover is a gap to fix in the translator or in the keys, never a reason to record more play sessions.

## Automatic first-run precook and cook-once durability

When `KYTY_AUTO_PRECOOK=1` (default), `PipelineCache::HasStartupPipelineData()` and `OpenManifest()` check `IsAutoPrecookNeeded()` across the active manifest directories (both shipped assets and cache directory) for the title stem and `/app0` path. If neither `<STEM>.compute.kpm` nor `<STEM>.shared.kpm` exists and no matching `<STEM>.autoprecook` receipt is present, `CodeStoreThread` runs `RunAutoPrecook()` before guest entry:

- Parses structured containers (`ScanShaderFiles` for Frostbite, Unreal `.pak`/`.ucas`, Unity `.bundle`/`.assets`, and `.kpm` manifests) and classifies raw files with `ClassifyAutoPrecookRawFile()` across parallel worker threads: pure media files (`.bk2`, `.usm`, `.webm`, `.bank`, `.resS`, etc.) are skipped, shader-bearing and small (`<= 64 MiB`) files are scanned exhaustively, and huge non-shader archives use parallel strided probing with hit expansion. Discovered shader programs stream into `<STEM>.code` (batched flushes) while `ExtractComputeRecipesFromBytes()` collects compute creation headers (matching `tools/compute_recipes.py`).
- Prepares compute manifest modules in parallel via the shared `PrepareComputeModules()` in `tools/precache/ComputePrepare.cpp`, writes `<STEM>.compute.kpm` atomically, merges any packaged `.kpm` manifests, and feeds the resulting jobs to the startup `ManifestWorker` pool.
- Records `<STEM>.autoprecook` atomically only when writing `<STEM>.compute.kpm` succeeds so subsequent launches skip the scan.

Additional cook-once durability safeguards:

- **Compute specialization adaptation and pruning**: `ResolveManifestSpecialization()` adapts non-generic compute recipes whose root counts drifted across recompiler changes (while still rejecting corrupt out-of-bounds `indirect_root` indices). `BuildManifestModule()` skips wasted guest-traversal retries on permanent non-RT refusals (`ManifestGuestTraversalWorthRetrying()`), records adapted specializations, prunes unreferenced stale compute entries when saving `.kpm`, and persists pruned stale identities in a build-stamp-keyed `<STEM>.stale` sidecar so read-only `.shared.kpm` entries are not re-translated on later launches.
- **Non-destructive shader store selection**: `SelectShaderStorePath()` preserves existing `.shaders` stores across build stamp and profile changes by opening `<TITLE>.<profile_hash>.shaders` instead of overwriting the base store. `PruneOldShaderStores()` reserves slots for the base store and active store and keeps up to 3 total stores per title.
- **NVIDIA sibling binary reuse**: When a primary `<device_hash>-<pipeline_hash>.bin` lookup or `Probe` misses on NVIDIA, `CreatePipelineWithBinary()` checks sibling `.bin` files in the same directory whose `(vendorID, deviceID, driverVersion, driver_id)` match (differing only in `pipelineCacheUUID`, e.g. `DISPLAY` set vs unset). Valid hits are promoted atomically to the active device key.
- **Crash-resilient incremental flushing**: `ShaderStoreWriter` flushes `.shaders` on every index chunk, throttled idle drains (every 5 s), `CheckpointIndex()` (which writes `.shaders.idx` atomically at startup completion without closing the writer), and `Finish()`. `CodeStoreThread` flushes `.code` in batches during scan and on throttled idle drains, and the manifest saver wakes on a 30-second startup cadence (immediately at startup completion) and a 2-second debounce (or immediately on >= 250 ms runtime module builds) during gameplay.

## Contents

- [The pipeline](#the-pipeline)
- [What is collected, and from where](#what-is-collected-and-from-where)
- [Files and what they depend on](#files-and-what-they-depend-on)
- [The stamp](#the-stamp)
- [What invalidates a precook](#what-invalidates-a-precook)
- [The store: `tools/precache/cache_store.py`](#the-store-toolsprecachecache_storepy)
- [The precook run: `kyty_precache`](#the-precook-run-kyty_precache)
- [Crashes and recovery](#crashes-and-recovery)
- [How the game finds the cache](#how-the-game-finds-the-cache)
- [Reading a session](#reading-a-session)
- [Tests](#tests)
- [What is not generic yet](#what-is-not-generic-yet)

## The pipeline

```
 title files + executable
        │  precache inventory        (CPU, minutes, reads every data file)
        ▼
 shaders.code  compute-recipes.txt  graphics-code.kpm  graphics-effects.kpm
        │  precache prepare            precache prepare-graphics     (CPU, no Vulkan)
        ▼                              ▼
 shaders.compute.kpm            shaders.graphics.kpm
        │                              │
        └──── cache_store.py init ─────┘          recorded <STEM>.kpm of earlier sessions
                       ▼                                       │ cache_store.py merge
          store/shared/<STEM>.code + <STEM>.shared.kpm  ◄──────┘
                       │  cache_store.py prepare <work>/_PipelineCache --stamp S
                       ▼
          kyty_precache <work> <TITLE> <VERSION> <limit>       (GPU, hours; under crash_gdb.py)
                       │
        ┌──────────────┼──────────────────────────┐
        ▼              ▼                          ▼
  <TITLE>.shaders   <TITLE>.bin           compute binaries  +  driver disk cache
  (SPIR-V, stamp)   (Vulkan cache,        (VK_KHR_pipeline_binary,   (NVIDIA: __GL_SHADER_DISK_CACHE_*)
                     device-signed)        keyed by device)
        │  cache_store.py import-stamp / index-binaries
        ▼
  store/by-stamp/S/…    store/compute-binaries/…
        │  cache_store.py prepare <game>/_PipelineCache --stamp S
        ▼
  game start  ──►  session  ──►  cache_store.py merge <game>/_PipelineCache --stamp S
        │
        └─►  tools/kyty_precook_audit.py  (zero compilation after guest entry)
```

`kyty_precache` is the real `PipelineCache` of the game, warmed from a manifest on a headless Vulkan device, so what it builds is exactly what the game would ask for. The CPU steps only decide *what to ask for*.

## What is collected, and from where

| Source | Produces | Written by | Notes |
|---|---|---|---|
| Every shader binary in the title's data folder and executable | `shaders.code`: the shader code store, one record per program hash | `precache inventory` (`kyty_precache --inventory`) | The code is in the clear in the data files. `--auto-bindings <executable>` recovers detached shader headers by validated creation argument offsets |
| The creation records the inventory finds | `compute-recipes.txt` (program-keyed with `--program-recipes`): how each compute program is created (workgroup size, resource words, scratch) | `precache inventory` through `tools/compute_recipes.py` | A program with no header recipe cannot be prepared and is listed in `unprepared.txt` |
| The effect bundle, `--graphics-bundle` | `graphics-passes.json`, `graphics-code.kpm`, `graphics-effects.kpm`: stage pairs and the graphics states the effects declare | `tools/graphics-precache/bundle.py` and `effects.py` | Only module lines (`M`), with stage libraries per chosen state, no pipeline lines (`P`) |
| The recipes, translated | `compute-*/_PipelineCache/<store>.compute.kpm` | `precache prepare` (`kyty_precache --prepare-compute` per program, on the CPU) | A module with no SPIR-V is dropped and counted |
| The stage states, prepared | `graphics-*/_PipelineCache/<store>.graphics.kpm` | `precache prepare-graphics` (`tools/graphics-precache/generic.py`) | |
| Earlier sessions | `<STEM>.kpm` (modules, pipelines and tessellation layouts the game created), `<STEM>.use` (the order shaders were first used in) | The game | Optional evidence of use. A precook that needs them does not serve a title nobody has played |

The manifest format is text: a `# kyty pipeline manifest v1` header, then `M <12 hex id> <stage> … code=<16 hex hash> [back=…]` lines for modules, `P v=<id> h=<id> d=<id> p=<id> …` lines for graphics pipelines that name the modules of their stages, and `T <16 hex key> …` lines for tessellation layouts. The shader code store is `KYTYCODE` magic and then `hash, words, size` records.

`cache_store.py init` and `merge` take the union of everything above into the **shared** store: code records by hash (the first copy wins), modules by id, pipelines as written, layouts by key (two layouts for one key must agree, or the merge stops). The shared store is where the refused list is applied: a refused hash is removed from the code and from every module and pipeline that cites it.

## Files and what they depend on

Names are for a title `<TITLE>` with stem `<STEM>` = `<TITLE>_<APP_VER>`. The game writes them in `_PipelineCache/`; the store keeps its copies in the folders shown.

| File | Holds | Depends on | Kept in the store at |
|---|---|---|---|
| `<STEM>.code` | Shader code store | The title only | `shared/` |
| `<STEM>.shared.kpm` | Modules and pipelines to build | The title and what was collected | `shared/` (the session folder links to it) |
| `<STEM>.kpm` | What this session recorded | The session | merged into `shared/` |
| `<STEM>.use` | Use order | The session | not handled by `cache_store.py` (see the end) |
| `<TITLE>.shaders` | Translated SPIR-V, one zstd frame per record, each with an xxh3 checksum. The header begins with the **stamp**, then the SPIR-V profile, the shared memory limit and the subgroup sizes | The stamp **and the device** | `by-stamp/<stamp>/` (`rt-emulated/` for emulated ray tracing) |
| `<TITLE>.bin` and `<TITLE>.<hex16>.bin` | The Vulkan pipeline cache, first line `KytyPC2:<vendor>:<device>:<driver>:<uuid>`; `<hex16>` names the cache of another device that shares the folder | Device, driver, `DISPLAY` (NVIDIA's cache UUID) | `by-stamp/<stamp>/` |
| `<TITLE>.linked`, `<TITLE>.linked-v1/` | Linked graphics library data | The stamp and the device | the files are copied, the `-v1` folder is rebuilt by the game |
| `<STEM>.compute-v1/` | One index per compute pipeline, graphics stage library or whole graphics pipeline: `<device key>-<pipeline key>.bin` (`VK_KHR_pipeline_binary`), magic `KYTYCB2`, then the key, size and xxh3 of each of the driver's binaries. Each binary is a file of its own, `<device key>-<xxh3>.rec`, written once and shared by every index that names it (NVIDIA puts the same 2 MiB compression dictionary in every large pipeline). A `KYTYCB1` file, which holds its binaries inline, is still read | The device key (vendor, device, driver version, driver id, `pipelineCacheUUID`) and the driver's own key of the whole creation info: SPIR-V of each stage, layout, specialization, fixed state. **Not** the stamp | `compute-binaries/`, shared by every stamp; the session folder holds a symbolic link |
| `compute-binary-keys.v1` | The binaries one stamp needs: a header `stamp manifest-sha256 profile device count` and the names | One stamp and one manifest | `by-stamp/<stamp>/` |
| the driver's disk cache | Everything the driver compiled | Driver, application name, `DISPLAY` | `nvcache/` of the store with `driver-cache-env` |

## The stamp

`core/kyty/CMakeLists.txt` lists the files that decide what the translator writes: `core/kyty/graphics/shader/**` (the recompiler), the pipeline store files (`pipelineStoreRecord.cpp`, `pipelineProgramHash.cpp`, `pipelineShaderModule.cpp`, `pipelineShaderOptions.h`, `pipelineStoreFormat.h`, `pipelineStoreTypes.h`, `pipelineLinkedStore.h`), `gpu_defs.h`, `gpu_format.cpp`/`.h` and `renderTargetLimits.h`. `core/kyty/cmake/shader_store_stamp.cmake` hashes the list of paths with the SHA-256 of each file (line endings normalised), keeps 16 hex digits, and writes `kytyShaderStoreStamp.h` in the build. `check_shader_store_sources.cmake` fails the build if a store source is missing from the list.

So **a change under `core/kyty/graphics/shader/**` changes the stamp**, and with it every precook. A change elsewhere does not, which is the trap in the next section. The recompiler's `SrtWalker.cpp` is left out of the list. The stamp of a worktree can be computed without a build: run `cmake -DLIST_FILE=<list> -DROOT=<core/kyty> -DOUTPUT=<out.h> -P core/kyty/cmake/shader_store_stamp.cmake`, where the list is `kytyShaderStoreSources.txt` of any build of the same sources.

The game reads the stamp from the first eight bytes of `<TITLE>.shaders`. A store of another stamp is not read: `StoreMismatch` logs `it was written by another build (stamp …, this build …)` and the game starts a new store. A store of the **same** stamp but another device profile moves to `<TITLE>.<hash of the header>.shaders`.

## What invalidates a precook

| Change | What stops working | Seen as |
|---|---|---|
| The stamp (translator, store format) | The translated store | A new `by-stamp/<stamp>/` is empty: all modules translate again on the CPU. The driver binaries of `compute-binaries/` stay valid: a pipeline whose creation info is unchanged gets the same key and is restored, so the driver compiles only what the new translator really changed |
| The GPU or the driver | The Vulkan cache (`KytyPC2` signature), the compute binaries (device key), the driver disk cache, the header profile of the store | `Vulkan pipeline cache: invalidating … (driver or data mismatch)`, `header profile differs` |
| `DISPLAY` set or unset | The NVIDIA `pipelineCacheUUID` changes, so the Vulkan cache and the driver's cache location change | The same message, in a session that follows a headless precook |
| The capacity of the sampled-image heap (the descriptor count of its set) | It is part of the pipeline layout, hence of every pipeline key, binary key and driver entry. The stamp does not see a change in how it is chosen when that change is outside the stamped files | Hundreds of compilations at startup after a build that changed it, while the stamp is unchanged. The precook tool builds its layout with `ImageHeap::CreateLayout` and the descriptor limits of its own device (`ReadSampledDescriptorLimits`), so the precook and the game must derive the same capacity on the same device. Change how it is chosen only together with a new precook |
| `KYTY_RT_STATS=1` | The game keeps its cache in `_PipelineCache/rt-stats/` and does not read the prepared one | `ray tracing statistics keep their own cache in …` |
| `KYTY_NATIVE_RT=0` | Another profile, the cache goes to `by-stamp/<stamp>/rt-emulated/` | |
| The title's `APP_VER` | The stem changes | |
| A new path of pipeline binaries added to the cooked set without a control session | Binaries the precook wrote that the game's pipeline keys do not match | Hundreds of large pipelines compile at startup. Before such a change is accepted, the criterion is: at start, the pipeline preparation reaches 100 % in under a minute with about zero pipelines created (`tools/precache/startup_gate.py`) |

## The store: `tools/precache/cache_store.py`

The store is a folder: `shared/`, `by-stamp/<stamp>[/rt-emulated]/`, `compute-binaries/`, `nvcache/`. Everything under `shared/` and `by-stamp/` is written under `shared/.lock` (an exclusive `flock`, `msvcrt.locking` on Windows) and replaced atomically, so two sessions and a precook can use it together. On Windows the `.compute-v1` link of a session folder is a junction, and the shared manifest is a copy when the account cannot create symbolic links (Developer Mode off), so run `prepare` again after a `merge` to pass the new manifest on. `prepare` and `import-stamp` replace the links WSL makes on a Windows drive, which Windows programs cannot open. The root is `--root`, or `$PRECOOK_CACHE_ROOT`, or `./precook-cache`. The stem is `--stem` or the single `*.code` found in the cache or in `shared/` (`$PRECOOK_STEM`); `--title` (`$PRECOOK_TITLE`) sets the file name stem of the store when the title id itself contains an underscore.

| Command | Does |
|---|---|
| `stamp <build>` | Prints the stamp of a build |
| `binary-dir --stamp S` | Prints the folder of the stamp, for the profile `KYTY_NATIVE_RT` asks for |
| `init --code F… --kpm F…` | Merges code stores and manifests into `shared/` |
| `merge <cache> [--stamp S\|--build B] [--recover]` | Merges the `.code` and the recorded `.kpm` of a session folder into `shared/`; with a stamp, runs `checkpoint` too |
| `checkpoint <cache> --stamp S [--recover]` | Keeps the progress of a session in `by-stamp/S/` |
| `prepare <cache> --stamp S` | Fills a session folder: `.code`, a link to the shared manifest, an empty own manifest, the stamp's `.shaders`/`.bin`/`.linked`, the `.rt-profile` marker, the `.compute-v1` link |
| `import-stamp <cache> --stamp S` | Copies the translated store and driver caches of a session folder into `by-stamp/S/` and ensures its compute binaries folder links to `compute-binaries/` (moving any files if it was a real folder) |
| `seed --from <store>` | Starts this store from the driver results of an earlier store of the same title: hard links to its binaries (a binary is written once and replaced by a rename, so the source never changes) and a real copy of its `nvcache/` (the driver writes it in place, and the binaries embed objects of it). Refuses when this store already holds another driver cache. Do not run it while a precook or a game uses either store |
| `refuse <hash> [reason]` | Appends to `shared/refused.txt` and removes the shader from `shared/` at once |
| `drop <hash>… [--stamp S] [--cache C]… [--store F]… [--kpm F]…` | Removes the shader from the shared manifest, the listed manifests and the translated stores (its module records, then the pipeline records that name those modules); the rest is byte for byte as it was |
| `signature <cache>` | Prints the device signature of the Vulkan cache a session wrote, for `--expected-device` |
| `index-binaries --stamp S --manifest M <log>…` | Writes the `compute-binary-keys.v1` of a stamp from the `kyty_precache: compute binary index/key` lines of the passes; refuses if the manifest is not the shared one any more or if the passes name two devices |
| `gc --stamp S [--index F] [--also-index S F]… [--dry-run]` | Removes compute binaries no listed index references, and the shared records no remaining binary names, for the devices the indexes name; refuses without a valid index, never touches other devices |
| `share-binaries` | Rewrites each `KYTYCB1` compute binary of `compute-binaries/` as a `KYTYCB2` index and moves its driver binaries out into shared `.rec` files; leaves a file whose checksums do not match as it was |
| `driver-cache-env [--app-name N] [--size-gib G]` | Prints `unset DISPLAY XAUTHORITY` and the `__GL_SHADER_DISK_CACHE*` exports that point at `nvcache/` |
| `status` | Counts of shared shaders, modules, pipelines and layouts, the compute binaries, the files of each stamp |

Rules that the tests pin down:

- **`checkpoint` keeps only progress.** A translated store is copied only when it carries the requested stamp and grows the one already kept (it must start with the same bytes). A driver cache is copied only when it carries a device signature and is larger than the kept one for the same signature. Emulated ray tracing profiles and `--recover` copy a store only when every frame up to its end passes its xxh3 checksum.
- **`--recover` is for a session that did not end well.** The game appends to its manifest and store while it runs, so after a crash the last manifest line and the last store frame can be half written. `merge --recover` ignores a final manifest line that has no newline; `checkpoint --recover` copies the store only if the new bytes are whole frames, and never saves a first store that may be cut.
- **`prepare` never creates a link as the session folder**, because the game writes into it.
- **`refuse` before any shared store exists is remembered**, and applied by the first merge.
- **`drop` leaves the store header and the other records untouched**, and cuts a half written tail when it rewrites a store, so the stamp check still passes.

## The precook run: `kyty_precache`

`tools/precache/Precache.cpp`, built by `tools/precache/build-precache` against a configured build (it links `libkyty_gpu.a` of that build and copies its `kytyShaderStoreStamp.h`, so tool and build cannot differ in the stamp; a tool built against another tree than its library mismatches the layout of `GraphicContext`, which the library refuses).

```
kyty_precache <work> <title> <version> <seconds> [--modules-only] [--compute-binaries] [--binary-index]
              [--expected-device <signature>] [--exclude-device <KytyPC2:…>] [--compute-key-probe] [--prune-binaries]
              [--manifest-dir dir] [--workers N] [--driver-jobs N]
kyty_precache --inventory [--jobs=N] <assets> <new output> [image …]
kyty_precache --prepare-compute [--functions=<path>] [<signatures>]      (one recipe on stdin)
```

It changes into `<work>`, opens a Vulkan device without a window, builds a `PipelineCache` on the store at `<work>/_PipelineCache/<title>.shaders` and lets the manifest warm-up run: modules first, then the pipelines, with compute pipelines created through `vkCreateComputePipelines` and their binaries read back with `vkGetPipelineKeyKHR`. Each second it prints the backlog; when the queue stays empty for three seconds it stops admission, optionally completes the compute binaries (`EnsureComputeBinaries` creates each large pipeline twice and checks that every key has its file), saves the Vulkan cache and exits.

| Output | Means |
|---|---|
| `kyty_precache: device key <16 hex>, signature <vendor:device:driver:uuid>, driver id N` | The device the cache is for. `--expected-device` compares the signature, and exits 12 on a mismatch |
| `kyty_precache: driver disk cache <path>, application <name>` or `… off` | Whether `__GL_SHADER_DISK_CACHE_PATH` and `_APP_NAME` were both set. When they are, the tool clears `DISPLAY` and `XAUTHORITY` itself |
| `kyty_precache: <n> s, queued modules …, queued pipelines …, running …, scan …, modules done …, pipelines done …` | Progress, every five seconds |
| `Pipeline manifest: idle at <s>: <n> modules compiled, … <n> failed, … waiting for their shaders; … compute pipelines created …, <n> failed; <n> compute failed; <n> records dropped after a fatal error` | The summary of a drained run. A clean run has no failed, no waiting and no dropped record |
| `kyty_precache: compute binaries: … complete` or `… incomplete` | The state of the binaries |
| `kyty_precache: compute binary index <device key> <count>` then `compute binary key <name>` lines | Only when the index is complete; read by `cache_store.py index-binaries` |
| `kyty_precache: saved after <s> s`, `kyty_precache: done` | The Vulkan cache was saved |

Exit codes: 0 drained, complete and saved; 124 the time ran out or something is incomplete; `128 + n` a signal; 12 device mismatch; 3 the device or the driver cache setup failed; 64 and 65 a bad argument or input; 77 the batch holds a program quarantined for this device. A run that ends by SIGTERM or SIGINT, once, drains the running compilations and saves; a second signal falls back to the default action.

What a good run needs, and why:

- **The same driver cache as the game.** The NVIDIA driver files its disk cache by application name; `__GL_SHADER_DISK_CACHE_APP_NAME` gives the precook and the game the same key. Each compute pipeline binary also embeds a shared 2 MiB object taken from that cache: a game that starts from another driver cache makes the driver refuse every binary and compile each large compute again.
- **The same `DISPLAY`.** `driver-cache-env` unsets it for both.
- **The driver's index is written on a clean exit.** A killed run loses its added entries.
- **One 4 GiB limit.** The driver's `.toc` stores 32-bit positions; past 4 GiB of `.bin` nothing is indexed. Move the folder aside before that, and keep the compute binaries (which have their own store) apart from it.
- **Memory.** Several compilations of large modules run together; set a memory ceiling with a systemd scope and let `--workers` / `--driver-jobs` (1 to 1024; or `KYTY_PRECACHE_WORKERS` positive, `KYTY_PRECACHE_DRIVER_JOBS` 1 to 6) cap the work; `--manifest-dir dir` reads manifests and `.use` without modifying `_PipelineCache` manifests, and omitting `--gpu-lock` in `precache driver` serializes only runs sharing the same `work` directory.

Reference numbers, one title of about 16,000 shaders and 30,000 modules, one machine with 32 hardware threads, an NVIDIA GPU and a 40 GB memory ceiling: scan 4 to 15 minutes; 4,800 compute modules prepared on the CPU; graphics stage libraries 39,000 (11,700 pre-rasterization, 27,300 fragment); GPU precook 12 minutes for the modules of at most 50,000 SPIR-V words and 45 minutes for the larger ones, with 20,000 compute binaries (46 GB) already in the store; whole store 49 GB.

## Crashes and recovery

The driver can crash while compiling one shader. `tools/precache/crash_gdb.py` runs under `gdb -batch -x` as the launcher of `kyty_precache`:

- it passes every signal except `SIGSEGV`, `SIGBUS`, `SIGILL`, `SIGFPE` and `SIGABRT`;
- on one of those it walks up to 96 frames for a function whose name matches `Libs::Graphics::…(Create|Find)…Pipeline`;
- in a graphics creation frame it reads the four stage pointers (`stages._M_elems[i]` or `stages[i]`, for vertex, hull, domain and pixel) and prints `[precook-crash] signal=… kind=graphics hash=<pixel or first stage> thread=… frame=… stages=vs:<hash>,…`; in a compute or module frame it reads `module.info.shader_hash` and prints `kind=compute` or `kind=module`; otherwise it prints `kind=unknown`;
- it prints a 24 frame backtrace, kills the inferior and exits with **139**; a normal exit passes the inferior's own code (`$_exitcode`, else 128 plus the signal).

The loop that a script runs around it:

1. Run `kyty_precache` under the wrapper. On 139 read the `[precook-crash]` line.
2. Never drop a shader that a real session recorded as used without looking at it: it will stall in game. The local script refuses automatically when a recorded manifest of a game session cites the hash, and stops after a bounded number of rounds (20).
3. `cache_store.py refuse <hash>` then `cache_store.py drop <hash> --stamp S --cache <work>/_PipelineCache`. The local script does this by itself for a crashing compute shader. For a graphics pipeline it stops, unless told to drop the vertex stage, because the `hash=` of a graphics crash is the pixel shader: read `stages=` and decide by hand.
4. Run again. The Vulkan cache, the translated store and the compute binaries are kept, so the run resumes.

The pass can also end with a crash that names no shader (exit 11 in the local script, `kind=unknown`): read the log, do not guess a hash.

## How the game finds the cache

`PipelineCacheDirectory()` is the relative path `_PipelineCache`, so the folder is looked up from the **working directory of the process**: the folder you start the converted title from. Inside it, `ShaderStorePath()` is `<TITLE_ID>.shaders` (Release builds, `KYTY_SHADER_CACHE` not `0`, no graphics debug dump), the manifest files use `PipelineCacheTitleStem(title_id)` = `<TITLE_ID>_<APP_VER>` (or the title id alone when `APP_VER` is empty), and `<STEM>.compute-v1` holds the compute binaries. With `KYTY_RT_STATS=1` the whole folder becomes `_PipelineCache/rt-stats/`, and the game logs that it does not read the prepared cache.

At start, the game loads the manifest (`Pipeline manifest: <n> modules, <n> pipelines in <path>`), reads the store header and the stamp, loads the Vulkan cache (`Vulkan pipeline cache: loaded <n> MB` or `invalidating …`), and warms everything on background workers while the loading screen shows the progress, for at most `KYTY_STARTUP_WAIT_SECONDS` (900). A stage the precook did not build is built when a draw or dispatch needs it, which is a compilation in game.

## Reading a session

`tools/kyty_precook_audit.py <stderr log> [--require-zero]` reads one run. It finds `guest_entry` (the first instruction of the title's code), and counts after it: shader builds (`[kyty-variant] build`), driver creations that required compilation (`[kyty-driver-pipeline] … mode=create event=compile_required`), unverified probes, and pipelines created at run time (`[kyty-startup] runtime_pipeline … route=…`, where `route=skipped` is a skipped draw). Work tagged `source=startup` is background startup work and is reported apart. The audit needs `KYTY_PIPELINE_COMPILE_AUDIT=1` (probes the driver with compilation disabled) and `KYTY_SHADER_VARIANT_LOG=1`, and it proves nothing for a run that never reached a draw or dispatch.

The on-screen notice (`CompileNotice.cpp`) shows the loading panel with progress while the startup preparation runs, and in play only a compilation that a draw or dispatch waits for.

`tools/precache/startup_gate.py` replays a finished cache without a window: it copies the cache (hard links for the Vulkan caches and the compute binaries), runs `kyty_precache` on the copy with the driver's disk cache off, and fails on any driver compilation, refused pipeline binary, driver cache that did not load, unresolved dependency, manifest release other than `ready`, or startup that built anything. It holds the shared GPU lock and needs the tool of the same stamp as the store.

`tools/stall-report.py` and `tools/kyty_pipeline_stalls.py` explain a wait after the fact ([START_HERE.md](START_HERE.md#measure)).

## Tests

```sh
python3 tools/tests/test_precache_store.py          # cache_store.py: stamp, merge, refuse, recovery, prepare, checkpoint, import-stamp, drop, index and gc
python3 tools/tests/test_precache_crash_gdb.py      # crash_gdb.py against small compiled programs (needs gdb and g++)
python3 tools/tests/test_kyty_precook_audit.py
python3 tools/tests/test_startup_gate.py
```

They are registered in `CMakeLists.txt` as `kyty_precache_store`, `kyty_precache_crash_gdb`, `kyty_precook_audit` and `kyty_startup_gate`. The store tests build real code stores, manifests and translated stores (zstd frames with xxh3 checksums) in a temporary folder; they need `libzstd` and `libxxhash` for the `drop` tests (on Windows, Python 3.14 and the build's `xxhash.dll`, found through `ANYPS5_XXHASH_DLL` or `PATH`) and skip them without. None of them needs a GPU or a title.

## What is not generic yet

These steps exist only in the maintainers' local tooling because they depend on one title's layout or on a session folder naming scheme. Each is a candidate for the same treatment as `cache_store.py` when a second user needs it:

| Local step | What it does | Why it is not here |
|---|---|---|
| Split of the manifest into passes (small modules, recipes seen in play, the large rest) | Runs three `kyty_precache` passes so that the small modules, which cover most startups, finish first, and a playable cache exists after about 12 minutes | It sorts by SPIR-V size read from earlier stores and from a sweep of one title. `kyty_precache` alone does the whole list in one pass |
| The "played" recipes pass | Gives the recipes a recorded session proves used their own pass and checkpoint | It depends on the `runs/*/_PipelineCache` layout of the maintainers' launcher |
| Device key of the game from the last session folder | Passes `--expected-device` automatically | Replaced by `cache_store.py signature <cache>` |
| Manifest overlay per stamp | Adds recipes known only to one stamp | Specific to the local branches |
| The loop of passes with the crash handling, locks against the GPU of the machine and a memory scope | Orchestrates everything above | `docs/user/PRECOOK.md` gives the commands to run by hand, and `crash_gdb.py` and `cache_store.py` are the generic parts of that loop |
| `<STEM>.use` merge | Keeps the order shaders are first used in, newest session first | It only matters with recorded sessions, which the first-launch goal does not use |
