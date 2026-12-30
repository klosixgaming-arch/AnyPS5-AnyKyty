# Precook the shaders of a title

A PS5 title ships its shaders as GPU machine code. AnyKyty translates each one to SPIR-V, builds the Vulkan pipelines that use them, and the GPU driver compiles those pipelines. Done while you play, this freezes the game for seconds to minutes. **Precooking** moves that work ahead of play, before you start the title.

**Automatic first-run precook is on by default (`KYTY_AUTO_PRECOOK=1`).** On a title's first launch with no existing compute or shared manifest and no matching `.autoprecook` receipt, AnyKyty automatically scans `/app0`, extracts compute shader creation headers, writes `<STEM>.code`, `<STEM>.compute.kpm`, and `<STEM>.autoprecook`, and cooks those shaders on the startup loading screen before guest entry. Subsequent launches skip the scan, restore from the indexed `.shaders` store and `.compute-v1/` binaries, and reuse cached shaders without recompiling. Set `KYTY_AUTO_PRECOOK=0` to disable automatic scanning.

For offline/CI precooking, full graphics effect bundle preparation, or crash-isolated recovery on large titles, use the manual tools below.

A clean precook from the title's files alone prepares the compute pipelines and, when the title ships a readable effect bundle, the graphics stage libraries (step 3c). Because step 3c prepares stage libraries rather than full linked graphics pipelines, a first launch without a play manifest may still compile full graphics pipelines, auxiliary pipelines, and any shader that cannot be translated off line. Merging the session back into the store after you quit (step 8) records that play manifest (step 3d), and the next precook picks up those pipelines so later launches compile nothing.

This guide takes you through building, storing, running, and auditing a precook. [PRECOOK_INTERNALS.md](../dev/PRECOOK_INTERNALS.md) explains how the pieces fit, for contributors.

## Contents

- [What you need](#what-you-need)
- [The steps at a glance](#the-steps-at-a-glance)
- [1. Build the tools and read the stamp](#1-build-the-tools-and-read-the-stamp)
- [2. Name the title](#2-name-the-title)
- [3. Collect what to precook](#3-collect-what-to-precook)
- [4. Fill the store](#4-fill-the-store)
- [5. Run the precook](#5-run-the-precook)
- [6. If the driver crashes](#6-if-the-driver-crashes)
- [7. Keep the result](#7-keep-the-result)
- [8. Start the title with it](#8-start-the-title-with-it)
- [9. Check that nothing compiles in game](#9-check-that-nothing-compiles-in-game)
- [When to precook again](#when-to-precook-again)
- [What a compilation in game looks like, and how to report it](#what-a-compilation-in-game-looks-like-and-how-to-report-it)
- [Troubleshooting](#troubleshooting)

## What you need

| | |
|---|---|
| System | Linux for the command line tools below. On Windows, `tools/precache/precook_gui.py` runs the same precook in a window, from a runtime folder whose `_PipelineCache` already holds the title's `<STEM>.code` and a manifest (step 5 explains that folder) |
| GPU | The GPU and the driver version you will play on. Everything the precook writes for the driver is tied to the device, so a precook made on another GPU, or before a driver update, does not serve this one |
| Time | Hours on a first run for a large title. The CPU steps take minutes: in one measurement the scan of a 580 GB data folder took 4 minutes, the graphics preparation 2 minutes, and the compute preparation 4 seconds for 40 programs. Then the GPU precook compiles the pipelines. One measured run of a title with about 16,000 shaders took 12 minutes for the small modules and 45 minutes for the large ones, with a driver cache that already held most of the work. A cold driver cache takes several times longer, because a single large compute shader can take the driver tens of seconds. A second run resumes and only does what is missing |
| Disk | Plan for 50 GB for a title of that size, plus the same again while you work: the compute pipeline binaries were 46 GB, the translated shader store 2.7 GB, the shader code 0.1 GB. Keep 100 GB free before you start |
| Memory | The precook runs several driver compilations at once, each of them large for big shaders. Give it a memory ceiling (`systemd-run --user --scope -p MemoryMax=…`) of at least 16 GB, and leave the rest of the machine alone while it runs |
| Tools | A build of AnyKyty (see [BUILD.md](../dev/BUILD.md)), Python 3.11 or newer, `gdb` (it names the shader when the driver crashes), `libzstd` and `libxxhash` (the Python tools load them) |
| Title files | The decrypted, relinked title ([USAGE.md](USAGE.md)) and its data folder |

## The steps at a glance

1. Build the precook tool and read the **stamp** of your build.
2. Find the title's **stem**, `<TITLE_ID>_<APP_VER>` (from `param.sfo` or `param.json`).
3. **Collect**: scan the title's files for every shader, and prepare compute and graphics stages on the CPU.
4. **Fill the store**: merge what you collected into one place that survives rebuilds.
5. **Precook** on the GPU: build every module and pipeline, with the driver's cache on.
6. **Recover** if the driver crashes on a shader.
7. **Keep** the result under the stamp of your build.
8. **Start** the title with it.
9. **Check** what, if anything, still compiles in game.

Steps 3 and 4 need no GPU. Step 5 uses the GPU for as long as it runs: do not start a game or another GPU test beside it.

Every command below uses these variables. Put them in your shell first.

```sh
ANYKYTY=$PWD                       # the AnyKyty source folder
BUILD=$ANYKYTY/build               # its build folder
STORE=$HOME/precook-store          # where the precook keeps everything it makes (step 4)
GAME=$HOME/games/mytitle           # the folder you start the converted title from
ASSETS=/path/to/title-data         # the title's real data folder (not a folder of symlinks such as $GAME/app0)
TITLE=<TITLE_ID>                   # TITLE_ID in sce_sys/param.sfo, or titleId in sce_sys/param.json
VERSION=<APP_VER>                  # APP_VER in sce_sys/param.sfo, or contentVersion in sce_sys/param.json
STEM=${TITLE}_${VERSION}
CS="python3 $ANYKYTY/tools/precache/cache_store.py --root $STORE --stem $STEM"
```

## 1. Build the tools and read the stamp

Build AnyKyty as usual, then build the precook tool against that build:

```sh
bash $ANYKYTY/tools/precache/build-precache $BUILD [output folder]
```

By default it writes `$BUILD/precache-tool/kyty_precache` next to the copy of the build's `kytyShaderStoreStamp.h`. Pass an optional second argument to write the tool, its runtime libraries, and `kytyShaderStoreStamp.h` to another folder instead (for example `$STORE/precache-tool`). The tool and the game must come from the same build: the tool links the same translator and the same pipeline code the game uses.

Read the stamp:

```sh
python3 $ANYKYTY/tools/precache/cache_store.py stamp $BUILD
```

It prints `0x` and 16 hex digits. The **stamp** is a hash of the sources that decide what the translator writes: the shader recompiler, the format of the shader store and the pipeline format. Any change to those sources gives a new stamp, and then every translated shader of an earlier stamp is out of date. Keep the number: step 7 stores the result under it, and step 8 asks for it.

```sh
STAMP=$(python3 $ANYKYTY/tools/precache/cache_store.py stamp $BUILD)
```

## 2. Name the title

The shader store, the manifests and the driver caches are named after the title: `<TITLE_ID>_<APP_VER>` for the code and the manifests, `<TITLE_ID>` for the translated store and the driver cache. Read both values from the title's metadata under `$ASSETS/sce_sys/`:

- `sce_sys/param.sfo`: `TITLE_ID` and `APP_VER`.
- `sce_sys/param.json`: `titleId` and `contentVersion` (converted PS5 titles often ship `param.json` instead of `param.sfo`).

If you have already started the title once, `ls $GAME/_PipelineCache` shows the exact stem the title uses.

A title that has no version (`APP_VER` or `contentVersion`) uses `<TITLE_ID>` alone as its stem.

## 3. Collect what to precook

The precook cooks what you list. The initial list comes from the title's own files, so you can precook before anyone has played the title.

**3a. Scan the title.** `inventory` reads the data folder and the executable, finds every shader binary, and derives how each compute shader is created:

```sh
python3 $ANYKYTY/tools/precache/precache --binary $BUILD/precache-tool/kyty_precache \
  inventory $ASSETS $STORE/inventory \
  --auto-bindings $GAME/<converted executable> --program-recipes \
  --graphics-bundle $ASSETS/<effect bundle>
```

- Point `ASSETS` at the title's **real** data folder, not a tree of symbolic links such as `$GAME/app0` when `app0` links into the dump: `inventory` does not follow links inside the assets tree and refuses a folder that contains them.
- `--auto-bindings` takes the relinked executable of the title and recovers the shader headers that are not stored next to their code. It reads ELF relocations, so on Windows, where the converted executable is a PE `game.exe`, give it the eboot ELF that `tools/unwrap_self.py` wrote instead.
- `--graphics-bundle` takes the title's `SGD5` effect bundle: a loose shader bundle file or shader archive inside `$ASSETS` holding 4096-byte-aligned `SGD5` shader/effect records (`sgaProg`). It lets the graphics stage libraries be prepared too. Leave it out for a title that ships no `SGD5` bundle: its graphics stages are then built in game when first drawn.
- The output folder must not exist. A scan reads the whole data folder, so give it a fast disk (4 minutes on a fast SSD for a large title, up to a quarter of an hour on slower storage).

The folder gets `shaders.code` (every shader binary found), `compute-recipes.txt` and, with the bundle, `graphics-code.kpm` and `graphics-effects.kpm`.

**3b. Translate the compute shaders.** This runs on the CPU:

```sh
python3 $ANYKYTY/tools/precache/precache --binary $BUILD/precache-tool/kyty_precache \
  prepare $STORE/inventory/shaders.code $STORE/inventory/compute-recipes.txt
```

It starts a translation only while the free memory is above the reserve `kyty_precache` keeps for itself: a fifth of the RAM, between 4 and 12 GiB, or `KYTY_ADMISSION_RESERVE_MB` when set (for example `KYTY_ADMISSION_RESERVE_MB=2048` on a 16 GiB machine that runs other work). It prints the folder it made, `compute-<random>`, next to the tool. Its `_PipelineCache` holds `shaders.compute.kpm`. A few modules can end without SPIR-V (recipe status `66` on the summary line), and a program that calls functions cannot always be translated off line (status `65`, see [Troubleshooting](#troubleshooting)). When any recipe ends with status `66` or another failure, `prepare` exits with code **1** even though it still wrote every module that translated into `shaders.compute.kpm`. Check the summary line and verify that `compute-<random>/_PipelineCache/shaders.compute.kpm` exists and lists the translated modules: if only a few recipes were skipped, continue to step 3c and step 4 (those skipped shaders build in game when used; `compute-<random>/results.tsv` and `<hash>-<index>/translate.log` name them). Stop only if `0 modules` were written or `shaders.compute.kpm` is missing.

**3c. Prepare the graphics stages**, if you scanned with a bundle:

```sh
python3 $ANYKYTY/tools/precache/precache --binary $BUILD/precache-tool/kyty_precache \
  prepare-graphics $STORE/inventory/shaders.code $BUILD/precache-tool/graphics-1 \
  --effects $STORE/inventory/graphics-code.kpm --effects $STORE/inventory/graphics-effects.kpm
```

The output folder must not exist and has to be next to the tool. Its `_PipelineCache/shaders.graphics.kpm` lists graphics stage libraries only, not full linked graphics pipelines.

**3d. Optional: manifests from earlier play.** When the title ran before on this machine, `$GAME/_PipelineCache/<STEM>.kpm` lists the exact pipelines it created, including full graphics pipelines that step 3c alone cannot list. Step 4 merges it. You do not need it for the first precook; after your first session, `cache_store.py merge` (step 8) brings it into the shared store so the next precook picks up those pipelines.

## 4. Fill the store

Merge what step 3 made into the store. The store is a folder that outlives rebuilds; it holds every shader binary and manifest, whatever the stamp.

```sh
$CS init --code $STORE/inventory/shaders.code --kpm $BUILD/precache-tool/compute-<random>/_PipelineCache/shaders.compute.kpm
$CS init --code $STORE/inventory/shaders.code --kpm $BUILD/precache-tool/graphics-1/_PipelineCache/shaders.graphics.kpm
$CS init --kpm $GAME/_PipelineCache/${STEM}.kpm        # step 3d, only if the file exists
$CS status
```

`status` shows the number of shaders, modules and pipelines. Merging twice does nothing. The store keeps `shared/<STEM>.code` (shader code, independent of the build) and `shared/<STEM>.shared.kpm` (the modules and pipelines to build).

A shader that crashes the driver goes on a list of refused shaders and never comes back (step 6).

## 5. Run the precook

Make a work folder for the run and put the store's data in it. The tool needs a folder shaped like the one the game writes into, named `_PipelineCache`:

```sh
WORK=$STORE/work-$STAMP
$CS prepare $WORK/_PipelineCache --stamp $STAMP
```

It copies the shared code, links the shared manifest, copies what an earlier run of the same stamp already finished, and links the folder of compute pipeline binaries to `$STORE/compute-binaries`. The line it prints says whether anything was already cooked for this stamp.

Set up the driver cache. NVIDIA's driver keeps a disk cache of everything it compiled, filed under the application name and the `DISPLAY` variable. The precook and the game must share that cache, so give both the same settings:

```sh
eval "$($CS driver-cache-env --app-name $TITLE)"
export KYTY_RT_STATS=0
```

`driver-cache-env` clears `DISPLAY` and `XAUTHORITY` (the driver's cache key depends on `DISPLAY`: a cache written without it is not read by a session that has it) and sets the cache folder to `$STORE/nvcache`. Put the same two lines in the script you start the title with, and start it without `DISPLAY` (a Wayland session needs none). Other drivers use their own cache folder (`MESA_SHADER_CACHE_DIR` on Mesa): give both runs the same one.

`KYTY_RT_STATS=0` matters. With `1` the game and the tool use `_PipelineCache/rt-stats/` and the prepared cache is not read. Any other `KYTY_*` setting that changes the shaders you build must have the same value in the precook and in the game: in particular, AnyKyty defaults to `KYTY_RT_EMULATION=1` (and native ray tracing on when supported, `KYTY_NATIVE_RT` unset), and the launcher passes the title's configured environment to both the precook and Play. If you start the title with a non-default value — for example `KYTY_RT_EMULATION=0` or `KYTY_NATIVE_RT=0` — export that exact same value here before running `kyty_precache` and again in step 8, otherwise ray tracing modules get a different ID and compile again in game. With `KYTY_NATIVE_RT=0` the store keeps the result in its own `rt-emulated` folder.

If you have started the title before on this GPU, read the device it ran on, so the precook can refuse to run on another one:

```sh
SIGNATURE=$($CS signature $GAME/_PipelineCache)
```

Run the precook. It is one long process and the only part that uses the GPU:

```sh
systemd-run --user --scope -p MemoryMax=32G -p MemorySwapMax=0 -- \
  nice -n 10 gdb -q -nx -batch -x $ANYKYTY/tools/precache/crash_gdb.py --args \
  $BUILD/precache-tool/kyty_precache $WORK $TITLE $VERSION 28800 \
  --compute-binaries --binary-index ${SIGNATURE:+--expected-device $SIGNATURE} \
  2>&1 | tee $WORK/precache.log
```

- `28800` is the longest run in seconds. A run that reaches it stops cleanly and writes what it did.
- `--compute-binaries` also stores the driver's binary for every large compute pipeline, so the game loads it instead of compiling. `--binary-index` records which binaries the run needs, for [housekeeping](#7-keep-the-result).
- `--workers N` and `--driver-jobs N` (accepting 1 to 1024; or `KYTY_PRECACHE_WORKERS` and `KYTY_PRECACHE_DRIVER_JOBS`, with `KYTY_PRECACHE_DRIVER_JOBS` clamped to 1 to 6) cap the work. When neither is set, `kyty_precache` defaults to at most 4 simultaneous compute compilations across all vendors, with at most 4 workers on the AMD proprietary driver and `min(half-cores, 6)` workers on other drivers, to avoid memory spikes.
- `tools/precache/precache driver <work>` runs selective, size-ordered, or time-boxed passes without modifying the stored manifest:
  - `--stage graphics|compute|all` cooks only graphics stages, only compute shaders, or everything.
  - `--from-kpm <manifest>` cooks only modules whose code hashes appear in that session manifest (useful after a driver or stamp update).
  - `--select <hashes>` cooks only modules listed in a 16-hex hash file.
  - `--max-words <N>` and `--size-order` skip oversized modules or cook smaller shaders first.
  - `--archive-order` orders modules by archive priority tier and `entry_idx` using `shader-order.txt` / `<STEM>.order` (written automatically by `inventory` and propagated by `cache_store.py init`/`prepare`).
  - `--ready-to-play` selects the archive-order fast-start subset (100% of Tier 0 graphics and compute with no word-size cap, 100% of Tier 1 compute when count is at most `--cs-small-full-limit` default `1500` or else the first `--cs-prefix-pct` default `35` percent plus all Tier 1 compute shaders at or below `--cs-small-max-words` default `1200` words, and the first `--gfx-prefix-pct` default `35` percent of Tier 1 graphics; excludes Tier 2+ and preserves the unfiltered manifest and existing .use order on non-tiered archives) and enables best-effort compute binaries (`--compute-binaries-best-effort`) for compute/all stages unless `--no-compute-binaries` is passed (pass `--compute-binaries` to require them).
  - `--order-file <path>`, `--tier0-cs-max-words <N>`, `--cs-prefix-pct <PCT>`, `--gfx-prefix-pct <PCT>`, `--cs-small-full-limit <N>`, `--cs-small-max-words <N>`, and `--max-tier <N>` override the metadata path and subset limits.
  - `--budget <seconds>` stops cleanly after the given time budget and saves progress for resumption.
  - Example ready-to-play pass: `python3 tools/precache/precache --binary $BUILD/precache-tool/kyty_precache driver $WORK --ready-to-play`
  - Example fast graphics-only pass: `python3 tools/precache/precache --binary $BUILD/precache-tool/kyty_precache driver $WORK --stage graphics`
  - Example session re-cook: `python3 tools/precache/precache --binary $BUILD/precache-tool/kyty_precache driver $WORK --from-kpm $GAME/_PipelineCache/${STEM}.kpm --compute-binaries`
  - Example resumable size-tiered pass: `python3 tools/precache/precache --binary $BUILD/precache-tool/kyty_precache driver $WORK --max-words 1600 --size-order --budget 3600 --compute-binaries`
- On Windows, run `python tools/precache/precook_gui.py --binary <kyty_precache.exe> --work <folder>` instead: it starts the same process in a window with a progress display and a Stop and save button.
- Do not run a game while it works.

It finishes when the log ends with `kyty_precache: done`. Read the exit code with `echo ${PIPESTATUS[0]}`:

| Exit code | Meaning |
|---|---|
| 0 | Everything built and saved |
| 124 | The time ran out or a part is still missing: run it again, it resumes |
| 128 + n | A signal (SIGTERM is 143) stopped it cleanly: run it again, it resumes |
| 139 | The driver crashed; the shader is named in the log (step 6) |
| 12 | This GPU or driver is not the one given by `--expected-device` |
| 3 | The Vulkan device could not be created |

**To stop it, send one SIGTERM to `kyty_precache`** (`pkill -TERM -x kyty_precache`). It stops taking work, finishes the compilations that run, saves, and exits; running it again resumes. Never kill it hard, and never stop it twice in a row: the driver only writes the index of its disk cache when the process ends on its own, and a hard kill throws away hours of compilation. On Windows, **Stop and save** in `precook_gui.py` does the same: it creates the file named by `KYTY_PRECACHE_STOP_MARKER`, which `kyty_precache` checks every second, and the run exits with code 130.

Progress is in the log: `kyty_precache: 125 s, queued modules …, queued pipelines …, modules done …` every five seconds, and `Pipeline manifest: idle at …` with the totals when the queue is empty.

## 6. If the driver crashes

A driver can crash while it compiles one particular shader. The `gdb` wrapper catches the crash and prints one line before it stops:

```
[precook-crash] signal=SIGSEGV kind=compute hash=00000000000000ab thread=… frame=…
```

`kind=graphics` adds `stages=vs:…,ps:…`, and the `hash` is then the pixel shader. A crash outside pipeline creation prints `kind=unknown` and no hash.

With a hash, refuse that shader, remove it from what the run already built, and run step 5 again:

```sh
$CS refuse <hash> "crashes the driver"
$CS drop <hash> --stamp $STAMP --cache $WORK/_PipelineCache
```

`refuse` takes the shader out of the shared store and keeps every later merge from bringing it back. `drop` takes its modules out of the translated store of the work folder and of the stamp, and removes the pipelines that name them. Everything else is kept, so the run resumes where it stopped.

A shader you drop is not precooked: the game builds it when first used, so it can still stall there. Report it ([see below](#what-a-compilation-in-game-looks-like-and-how-to-report-it)) with the driver version.

## 7. Keep the result

When the run ends with exit code 0, store it under the stamp:

```sh
$CS import-stamp $WORK/_PipelineCache --stamp $STAMP
$CS index-binaries --stamp $STAMP --manifest $STORE/shared/${STEM}.shared.kpm $WORK/precache.log
$CS status
```

`import-stamp` copies the translated store and the driver caches to `$STORE/by-stamp/$STAMP/`. When `$WORK/_PipelineCache` was set up with `prepare` (step 5), its compute-binaries folder is already a symbolic link to `$STORE/compute-binaries/`, so `kyty_precache` wrote the binaries straight into the shared store and `import-stamp` has nothing to move (it only moves binaries out of a real folder, such as a cache created without `prepare`). `index-binaries` writes the list of binaries this stamp needs. Stores of other stamps stay beside it, so you can go back to an earlier build.

To free disk later, once you no longer use older stamps:

```sh
$CS gc --stamp $STAMP --dry-run     # shows what would go
$CS gc --stamp $STAMP               # removes the binaries no kept stamp lists
```

`gc` refuses to run if an index is missing or older than the manifest. Give `--also-index <stamp> <index>` for every other stamp you keep. Do not run it while a precook or a game uses the store.

Do not delete `$STORE/nvcache` to save space. If the driver's cache file there nears 4 GiB, move the folder aside instead and start a new one: that driver (observed with NVIDIA 595 on Linux) indexes the file with 32-bit positions and stops indexing past 4 GiB, after which every precook compiles everything again.

## 8. Start the title with it

The game reads `_PipelineCache/` in the folder it starts from. Fill that folder for the stamp of the build you run, then start the title:

```sh
$CS prepare $GAME/_PipelineCache --stamp $STAMP
cd $GAME
eval "$($CS driver-cache-env --app-name $TITLE)"
export KYTY_RT_STATS=0
./<converted executable>
```

`prepare` refuses a symbolic link as the cache folder, because the game writes into it. It overwrites the translated store and the driver caches that the stamp holds, and leaves other files where they are: a store of another stamp would be rejected as written by another build, and the game would build a new one. Move an old `_PipelineCache` aside first (do not delete it, it may hold the only copy of recorded manifests) so you start from the precook.

After you quit, bring what the game learned back to the store:

```sh
$CS merge $GAME/_PipelineCache --stamp $STAMP
```

`merge` adds the shaders and pipelines the session registered to the shared store and keeps the progress of the driver cache. If the game crashed, use `--recover`: it ignores the half-written last line of the manifest and keeps only the store growth that is complete. A script that starts the title should run `merge` after every session, and `merge --recover` after one that did not end well.

## 9. Check that nothing compiles in game

Start the title once with the audit on and keep its error output:

```sh
KYTY_PIPELINE_COMPILE_AUDIT=1 KYTY_SHADER_VARIANT_LOG=1 ./<converted executable> 2> run.log
```

Play the first scenes, quit, and read the log:

```sh
python3 $ANYKYTY/tools/kyty_precook_audit.py run.log --require-zero
```

The tool prints a JSON report and exits with 0 when the title built no shader and no pipeline after it started running. The fields that matter:

| Field | You want |
|---|---|
| `zero_compilation_observed` | `true` |
| `guest_shader_builds` | `0`: no shader was translated after the title started |
| `guest_creates_requiring_compilation` | `0`: no pipeline needed a driver compilation after it started |
| `guest_compile_required_variants` | empty; otherwise the kind and variant of each one |
| `guest_unverified_driver_probes` | `0` |
| `guest_pipeline_miss_routes` | empty; `skipped` there means a draw was skipped |
| `manifest_release_before_guest` | the startup preparation ended before the title's code ran |
| `background_startup_*` | work done in the background after start, counted apart |

Exit code 1 means the log has no proof of zero compilation: either something compiled or the run never reached a draw or dispatch. Exit code 2 means the log cannot be read as a single run.

For a faster check that needs no window, `tools/precache/startup_gate.py` replays a precooked cache with the precook tool and counts the compilations. It needs the tool of the same build (`--tool`), a copy of the cache (`--cache`, left untouched), a new work folder (`--work`) and a lock file held shared (`--lock`): `flock -s <lock file> python3 tools/precache/startup_gate.py …`. Note that `startup_gate.py` defaults `KYTY_RT_EMULATION` to `0` when unset; pass the same `KYTY_RT_EMULATION` value used in step 5.

## When to precook again

The store keeps everything that does not depend on the build, so the next precook only does what changed. Run steps 1, 5, 7 and 9 again (and 3 when the title itself changed) when:

| What changed | Why |
|---|---|
| The stamp | The translator changed, so every module translates again. The driver's work is kept: `compute-binaries` files each pipeline and stage library under the driver's key of its whole description, shared by every stamp of the store, so only the pipelines whose SPIR-V or state really changed compile again (see below) |
| The GPU or the driver version | The Vulkan cache, the compute binaries and the driver's disk cache are written for one device and one driver. A different device writes its own translated store beside the old one |
| The title's version (`APP_VER` or `contentVersion`) | The stem changes and the store starts again |
| A build that changes the pipeline layout | A change to the number of sampled-image slots (the capacity of the image heap) or to another part of the pipeline layout changes every pipeline key without changing the stamp. After such an update the audit in step 9 shows compilations. Precook again |
| `DISPLAY` set differently, or another application name for the driver cache | The driver's cache is not found, so everything compiles again |

**What a stamp change costs.** Keep one store per title and GPU, and precook every new stamp in it. Step 5 then translates every module again on the CPU, restores each unchanged pipeline from its driver binary, and compiles only the rest. `$CS prepare` says how many driver binaries the new stamp can reuse. Measured on a title of 26,000 modules, 4,900 compute pipelines and 15,400 stage libraries, on the same machine:

| Precook | GPU step | Compiled | Reused |
|---|---|---|---|
| First stamp, empty store | 80 min | 20,018 | 0 |
| New stamp after a translator refactor that changed 134 of 3,755 compute shaders | 12.4 min | 186 | 20,668 |
| New stamp, no SPIR-V changed | 3.3 min | 0 | 20,854 |

The time left is the translation and, when something changed, the longest of the new compilations. A new store starts empty and compiles everything. To start one from an earlier store of the same title and GPU, run `$CS seed --from <earlier store>` before step 5: it links the driver binaries (no extra disk space) and copies the driver cache they depend on. Run it while nothing uses either store, and start the title with the driver cache of the new store.

After every update of AnyKyty, run step 9: the stamp check catches translator changes, the audit catches the rest.

## What a compilation in game looks like, and how to report it

On screen, the title loads with a **Compiling shaders** panel and a progress bar while the startup work runs. During play, a small `Compiling shaders (N s)` notice appears at the bottom left only when a draw or a dispatch is waiting for a compilation, that is, only when the game is stuck on one. Compilations that run in the background do not show.

In the log, with the audit on (step 9):

| Line | Means |
|---|---|
| `[kyty-driver-pipeline] kind=<graphics\|compute> variant=<id> mode=create event=compile_required …` | The driver had to compile a pipeline that no cache held. This is what step 9 counts |
| `[kyty-variant] build … @<ns>` | A shader was translated in game |
| `[kyty-startup] runtime_pipeline … route=<route> variant=<id> shader=<hash>` | A draw or dispatch created a pipeline that the startup preparation did not have |
| `[kyty-gpl] stall …` | A pipeline wait or a translation took 100 ms or more (`KYTY_PIPELINE_STALL_LOG_MS` changes the limit); the line ends with `why=` |
| `Pipeline manifest: startup modules N built, … graphics pipelines N built, … compute pipelines N built …` | The startup preparation. Anything built there was not precooked |
| `Vulkan pipeline cache: invalidating … (driver or data mismatch)` | The driver cache was written by another device, driver or `DISPLAY` |
| `[kyty-startup] manifest_release … result=<ready\|partial\|…> … elapsed_s=` | How the startup preparation ended and how long it took |

To report a compilation in game, open an issue with:

1. The report of `python3 tools/kyty_precook_audit.py run.log` (JSON), and the lines above that your log holds. Do not attach the title's files or the cache.
2. The stamp, the commit of your AnyKyty build, your GPU and driver version.
3. What you ran: the precook exit code and the last 30 lines of `precache.log`, the variables of step 5, and whether you started the title with `DISPLAY` unset.
4. The title's engine, if you know it, and the scene. Do not name the title in a public issue.

`python3 tools/stall-report.py <session folder>` classifies each wait by cause and is the most useful extra file.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `cache_store.py: no <title>_<version>.code found` | Give `--stem`, or run `init` before the first command that needs the shared store |
| `$CS prepare` says `nothing precooked for this stamp` | Expected before the first precook and after a stamp change; the line then counts the driver binaries the stamp can reuse. If it says `compute-binaries is empty` for a title you precooked before, `--root` names another store: use the old one, or `seed --from` it. After a precook of this stamp: `import-stamp` was not run (step 7) |
| The run ends with 124 each time | The time limit is too short, or work is still missing after the end. Read the last `Pipeline manifest:` line; run again to resume |
| Exit code 12 | The GPU or the driver differs from the one the `SIGNATURE` came from. Precook on the machine that plays, or drop `--expected-device` |
| `records left out` in the log | A manifest line was rejected. The run stops; check the manifest in the work folder |
| Everything compiles again after a restart | The driver cache was not found: compare `DISPLAY`, the cache folder and the application name between the precook and the game, and check the size of the driver's cache file (4 GiB limit above) |
| The title stops at the loading panel for a long time | The startup preparation is building what the precook lacks. `KYTY_STARTUP_WAIT_SECONDS=0` lets the title start at once and builds in the background ([ANYKYTY.md](ANYKYTY.md)) |
| A few shaders always build in game | They could not be translated off line (calls through function tables) or you refused them in step 6. Report them as above |
