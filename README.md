**English** | [Português (Brasil)](docs/user/README.pt-BR.md) | [Español](docs/user/README.es.md) | [Català](docs/user/README.ca.md) | [Français](docs/user/README.fr.md) | [Italiano](docs/user/README.it.md) | [简体中文](docs/user/README.zh-CN.md) | [Русский](docs/user/README.ru.md) | [Bahasa Indonesia](docs/user/README.id.md) | [Polski](docs/user/README.pl.md) | [日本語](docs/user/README.ja.md) | [தமிழ்](docs/user/README.ta.md) | [العربية](docs/user/README.ar.md) | [Ελληνικά](docs/user/README.el.md) | [Türkçe](docs/user/README.tr.md) | [עברית](docs/user/README.he.md) | [Deutsch](docs/user/README.de.md) | [Română](docs/user/README.ro.md)

**English** | [Português (Brasil)](docs/user/README.pt-BR.md) | [Español](docs/user/README.es.md) | [Català](docs/user/README.ca.md) | [Italiano](docs/user/README.it.md) | [简体中文](docs/user/README.zh-CN.md) | [Русский](docs/user/README.ru.md) | [Bahasa Indonesia](docs/user/README.id.md) | [Polski](docs/user/README.pl.md) | [日本語](docs/user/README.ja.md) | [العربية](docs/user/README.ar.md) | [Ελληνικά](docs/user/README.el.md) | [Türkçe](docs/user/README.tr.md) | [עברית](docs/user/README.he.md)

# AnyKyty

**PS5 games as native Linux and Windows programs, with the Kyty graphics core on Vulkan.**

[![CI](https://img.shields.io/github/actions/workflow/status/simnJS/AnyPS5/anykyty.yml?branch=AnyKyty&label=CI&logo=githubactions&logoColor=white)](https://github.com/simnJS/AnyPS5/actions/workflows/anykyty.yml)
[![Licence: GPL-2.0](https://img.shields.io/badge/licence-GPL--2.0-blue)](LICENSE)
[![Platforms: Linux, Windows](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows-0a7bbb)](docs/dev/START_HERE.md#build)
[![GPUs: NVIDIA, AMD](https://img.shields.io/badge/GPUs-NVIDIA%20%7C%20AMD-555555)](#status)
[![Good first issues](https://img.shields.io/github/issues/simnJS/AnyPS5/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/simnJS/AnyPS5/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
[![Discussions](https://img.shields.io/github/discussions/simnJS/AnyPS5?label=discussions)](https://github.com/simnJS/AnyPS5/discussions)
[![Managed with HangarAI](https://img.shields.io/badge/managed%20with-HangarAI-7aa2f7?labelColor=14151d&logo=data:image/svg%2bxml;base64,77u/PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxMDI0IDEwMjQiIHdpZHRoPSIxMDI0IiBoZWlnaHQ9IjEwMjQiIHJvbGU9ImltZyIgYXJpYS1sYWJlbD0iSGFuZ2FyQUkiPgogIDxkZWZzPgogICAgPGxpbmVhckdyYWRpZW50IGlkPSJ0aWxlIiB4MT0iMCIgeTE9IjAiIHgyPSIwLjQyIiB5Mj0iMSI+CiAgICAgIDxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iIzI0MjczOSIgLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjMTQxNTFkIiAvPgogICAgPC9saW5lYXJHcmFkaWVudD4KICA8L2RlZnM+CiAgPHJlY3Qgd2lkdGg9IjEwMjQiIGhlaWdodD0iMTAyNCIgZmlsbD0idXJsKCN0aWxlKSIgLz4KICA8cmVjdCB4PSIyMDAiIHk9IjIwMCIgd2lkdGg9IjI2MCIgaGVpZ2h0PSI2MjQiIGZpbGw9IiM3YWEyZjciIC8+CiAgPHJlY3QgeD0iNTM4IiB5PSIyMDAiIHdpZHRoPSIyODYiIGhlaWdodD0iMjYwIiBmaWxsPSIjYzBjYWY1IiAvPgogIDxyZWN0IHg9IjUzOCIgeT0iNTM4IiB3aWR0aD0iMjg2IiBoZWlnaHQ9IjI4NiIgZmlsbD0iI2MwY2FmNSIgLz4KPC9zdmc+Cg==)](https://hangarai.dev)


**[Start here](docs/dev/START_HERE.md)** · **[Map of work](https://github.com/simnJS/AnyPS5/issues/708)** · **[Precook a title](docs/user/PRECOOK.md)** · **[Report a title](https://github.com/simnJS/AnyPS5/issues/new?template=anykyty_game_test.yml)** · **[Architecture](docs/dev/ARCHITECTURE.md)**

</div>

AnyKyty takes a PS5 game you dumped yourself and turns it into a program your PC runs directly: no emulator, no virtual machine. The [AnyPS5](https://github.com/boykopovar/AnyPS5) [relinker](core/relinker) converts the game once, AnyPS5's [system libraries](core/libs/prx) answer its calls, and the Kyty graphics core turns its GPU work into Vulkan. It is young and experimental, built from source, and moving fast.

## Why it is worth a look

- **One line, everything in it.** Since 2 Dec 2026, `AnyKyty` is the only branch: the shader model work and architecture v2, which lived on their own branches, are merged into it, with the contributor pull requests of the same week.
- **No shader compilation in game.** A title's shaders can be translated and compiled before its first launch, so it starts with nothing left to compile: [precook a title](docs/user/PRECOOK.md).
- **Every run profiles itself.** Each run writes a flamegraph and a short report of where its frame time went, with nothing to set: [profiling](docs/dev/PROFILING.md).
- **Faster than native Kyty on the same PC.** A Unity title, uncapped: 182.9 FPS on AnyKyty against 112.4 for native Kyty ([measured](#measured)).
- **Linux and Windows, NVIDIA and AMD.** Contributors run titles and tests on GPUs and systems the maintainers don't have.
- **Built in the open, measured in the open.** More than thirty people besides the maintainer have code in AnyKyty. Every speed change comes with an in-run A/B on the same scene, and AI-assisted work is welcome.
- **Experiments that pay off.** In an experiment ([#150](https://github.com/simnJS/AnyPS5/issues/150)), a Rust model of the memory tracker replayed 299.6 million in-game calls identically to the C++ tracker, and writing its specification found four bugs in the C++, now fixed. The tracker that ships stays C++.

## Measured

```mermaid
xychart-beta
    title "A Unity title, uncapped, Ryzen 9 7950X3D + RTX 4080 SUPER"
    x-axis ["Kyty, native", "AnyKyty"]
    y-axis "Frames per second" 0 --> 200
    bar [112.4, 182.9]
```

<details>
<summary>How these numbers were taken</summary>

The same in-game scene, warm shader and pipeline caches, uncapped (`ANYPS5_VBLANK_HZ=360` on AnyKyty, `--vblank-frequency 360` on native Kyty), the other settings at their defaults. Ryzen 9 7950X3D, RTX 4080 SUPER (NVIDIA 595.99.02), Ubuntu 26.04. AnyKyty: two sessions on 18 Nov 2026 (`e535bb49ed`), 177.2 and 188.7 FPS. Native Kyty: two sessions on 17 Nov 2026, 106.3 and 118.6 FPS. The title loads a slightly different world on each launch, so treat the gap as approximate, not the decimals.

CPU time per draw call in the same sessions, one thread per stage:

| Stage | AnyKyty | Native Kyty |
|---|---|---|
| Execute | 3.64 µs | 7.23 µs |
| Resolve | 3.08 µs | 6.26 µs |
| Record | 2.49 µs | 4.00 µs |
| Command processor | 1.59 µs | 3.40 µs |

From a contributor, the first cutscene of a native PS5 title: 29.6 FPS (one run of 106 s, 20 Nov 2026, `82039de925`), RX 9070 XT with RADV (Mesa 26.2.6), Linux ([#32](https://github.com/simnJS/AnyPS5/issues/32)).

These numbers were taken before the 2 Dec line. New ones will be taken on it, with the profiler every run now carries.

</details>

## Running tests

The [relinker tests](docs/dev/BUILD.md#relinker-only) do not require submodules or a GPU.
From the repository root, run:

```sh
cmake -S . -B build-relinker -G Ninja -DCMAKE_BUILD_TYPE=Release -DANYPS5_RELINKER_ONLY=ON -DBUILD_TESTING=ON
cmake --build build-relinker
ctest --test-dir build-relinker --output-on-failure
```

For the full test suite, see [Build and test](CONTRIBUTING.md#build-and-test).


## Status

As of 2 Dec 2026 (`AnyKyty` at `ea9a09129b2d`). **PS5 titles only**: the Kyty driver, now the only one, does not run PS4 titles (GNM).

- **Where the work is.** The maintainers work on one large native PS5 title. The goal is to play it as on the console, in this order: no compilation in game, correct rendering, then frame rate. What they learn on it goes into the shared code, not into title-specific switches.
- **Earlier reports.** Before 2 Dec, titles on Unity, Unreal Engine 4 and several in-house engines reached the game or played, on Linux and Windows, with NVIDIA and AMD. Those runs used older code, and the old reports were closed with the move to the single line. A new run on this line helps a lot: [report a title](https://github.com/simnJS/AnyPS5/issues/new?template=anykyty_game_test.yml), working or not.
- **Missing so far.** Any Unreal Engine 5 title, any Intel GPU, and a title that reaches the game on Windows with AMD.

## How it works

```mermaid
flowchart LR
    dump["PS5 game<br/>(your own dump)"] --> relinker["relinker<br/>converts it once"]
    relinker --> app["native Linux or<br/>Windows program"]
    app --> libs["AnyPS5 system libraries<br/>libkernel, libc, libSceAgc…"]
    libs --> shim["KytyShim<br/>memory, faults, presentation"]
    shim --> cp
    subgraph kyty["Kyty graphics core"]
        cp["command processor"] --> resolve["Resolve"] --> execute["Execute"] --> record["Record"]
    end
    record --> vulkan["Vulkan"] --> gpu["your GPU"]
```

The game's own code runs natively on your CPU. Its command buffers go through the Kyty stages, one thread each: the command processor decodes them, Resolve prepares resources ahead, Execute records each draw and dispatch, Record submits to Vulkan. The game's GPU programs are translated to SPIR-V, ahead of time when the title is precooked. [Architecture](docs/dev/ARCHITECTURE.md) has the details, and the flamegraph of your own run shows where the time goes.

## Quick start

Linux: Git, CMake 3.21 or newer, Ninja, GCC 14 and LLVM 21 (`clang`, `clang++`, `ld.lld` and `llvm-profdata`, on `PATH`).

```sh
git clone --recurse-submodules https://github.com/simnJS/AnyPS5.git
cd AnyPS5
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DANYPS5_KYTY_JOBS="$(nproc)"
cmake --build build --target kyty_gpu libs relinker --parallel "$(nproc)"
```

Convert the extracted, decrypted executable of your game, put the libraries (`build/core/libs/libs/*.prx`) in a `libs/` folder beside the output, and start it:

```sh
build/core/relinker/relinker source/input.elf app.elf
./app.elf
```

For a large title, [precook its shaders](docs/user/PRECOOK.md) before the first launch, or its first minutes will stop while shaders compile. No other setting is needed: the defaults are the fastest and most stable choices measured.

<details>
<summary>Windows, packages, tests and player options</summary>

- Windows (WinLibs GCC 15.2 and LLVM 21), the package list for Ubuntu, and how to run the tests: [Start here](docs/dev/START_HERE.md#build).
- The options a player may want (fullscreen, GPU, output resolution, frame-rate cap): [the AnyKyty page](docs/user/ANYKYTY.md#settings).
- Conversion options, module folders and add-ons: [usage](docs/user/USAGE.md).
- Where a run's time goes: [profiling](docs/dev/PROFILING.md).

</details>

## Join us

**Goal #1: a large native PS5 title that plays as on the console.** No compilation in game, correct rendering, then frame rate. [The map of work](https://github.com/simnJS/AnyPS5/issues/708) says what is open and where to start. There is work at every size around it, and most of it needs no knowledge of the code base yet.

| You have | You can |
|---|---|
| 30 minutes and a PS5 game you dumped | [Test it and send the report](https://github.com/simnJS/AnyPS5/issues/new?template=anykyty_game_test.yml) |
| An AMD or Intel GPU, or Windows | Run the tests or a title on hardware the maintainers don't have ([#705](https://github.com/simnJS/AnyPS5/issues/705)) |
| An evening and some C++ or Python | Pick a [good first issue](https://github.com/simnJS/AnyPS5/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22), or a system library: kernel ([#698](https://github.com/simnJS/AnyPS5/issues/698)), services ([#699](https://github.com/simnJS/AnyPS5/issues/699)), audio ([#700](https://github.com/simnJS/AnyPS5/issues/700)), input ([#701](https://github.com/simnJS/AnyPS5/issues/701)), save data ([#702](https://github.com/simnJS/AnyPS5/issues/702)), network ([#703](https://github.com/simnJS/AnyPS5/issues/703)) |
| A taste for GPUs and performance | The [shader model](https://github.com/simnJS/AnyPS5/issues/499), [CPU-side performance](https://github.com/simnJS/AnyPS5/issues/707), or [tests and tools](https://github.com/simnJS/AnyPS5/issues/706) |

Read [Start here](docs/dev/START_HERE.md) before your first pull request: building, testing, measuring, the rules, and how a pull request gets in. Questions go to [Discussions](https://github.com/simnJS/AnyPS5/discussions).

## Contributors

Everyone below has code in AnyKyty, by merged pull requests. Thank you!

<p>
<a href="https://github.com/simnJS"><img src="https://github.com/simnJS.png?size=96" width="48" height="48" alt="simnJS" title="simnJS"></a>
<a href="https://github.com/mjnhbg3"><img src="https://github.com/mjnhbg3.png?size=96" width="48" height="48" alt="mjnhbg3" title="mjnhbg3"></a>
<a href="https://github.com/klosixgaming-arch"><img src="https://github.com/klosixgaming-arch.png?size=96" width="48" height="48" alt="klosixgaming-arch" title="klosixgaming-arch"></a>
<a href="https://github.com/Raghav314"><img src="https://github.com/Raghav314.png?size=96" width="48" height="48" alt="Raghav314" title="Raghav314"></a>
<a href="https://github.com/leszczy"><img src="https://github.com/leszczy.png?size=96" width="48" height="48" alt="leszczy" title="leszczy"></a>
<a href="https://github.com/slopgobblercobbler"><img src="https://github.com/slopgobblercobbler.png?size=96" width="48" height="48" alt="slopgobblercobbler" title="slopgobblercobbler"></a>
<a href="https://github.com/gurtgg"><img src="https://github.com/gurtgg.png?size=96" width="48" height="48" alt="gurtgg" title="gurtgg"></a>
<a href="https://github.com/fogydes"><img src="https://github.com/fogydes.png?size=96" width="48" height="48" alt="fogydes" title="fogydes"></a>
<a href="https://github.com/adam25136"><img src="https://github.com/adam25136.png?size=96" width="48" height="48" alt="adam25136" title="adam25136"></a>
<a href="https://github.com/birdmarty"><img src="https://github.com/birdmarty.png?size=96" width="48" height="48" alt="birdmarty" title="birdmarty"></a>
<a href="https://github.com/smecherucarbarou"><img src="https://github.com/smecherucarbarou.png?size=96" width="48" height="48" alt="smecherucarbarou" title="smecherucarbarou"></a>
<a href="https://github.com/SleglJan"><img src="https://github.com/SleglJan.png?size=96" width="48" height="48" alt="SleglJan" title="SleglJan"></a>
<a href="https://github.com/XatiX"><img src="https://github.com/XatiX.png?size=96" width="48" height="48" alt="XatiX" title="XatiX"></a>
<a href="https://github.com/Kikoarl"><img src="https://github.com/Kikoarl.png?size=96" width="48" height="48" alt="Kikoarl" title="Kikoarl"></a>
<a href="https://github.com/Felipebmaitan"><img src="https://github.com/Felipebmaitan.png?size=96" width="48" height="48" alt="Felipebmaitan" title="Felipebmaitan"></a>
<a href="https://github.com/discordbarca"><img src="https://github.com/discordbarca.png?size=96" width="48" height="48" alt="discordbarca" title="discordbarca"></a>
<a href="https://github.com/gmankab"><img src="https://github.com/gmankab.png?size=96" width="48" height="48" alt="gmankab" title="gmankab"></a>
<a href="https://github.com/Ryongen"><img src="https://github.com/Ryongen.png?size=96" width="48" height="48" alt="Ryongen" title="Ryongen"></a>
<a href="https://github.com/Celegans12"><img src="https://github.com/Celegans12.png?size=96" width="48" height="48" alt="Celegans12" title="Celegans12"></a>
<a href="https://github.com/relativespace2K"><img src="https://github.com/relativespace2K.png?size=96" width="48" height="48" alt="relativespace2K" title="relativespace2K"></a>
<a href="https://github.com/Nawid3333"><img src="https://github.com/Nawid3333.png?size=96" width="48" height="48" alt="Nawid3333" title="Nawid3333"></a>
<a href="https://github.com/DealPotato"><img src="https://github.com/DealPotato.png?size=96" width="48" height="48" alt="DealPotato" title="DealPotato"></a>
<a href="https://github.com/mrfelek"><img src="https://github.com/mrfelek.png?size=96" width="48" height="48" alt="mrfelek" title="mrfelek"></a>
<a href="https://github.com/Scramblrrrr"><img src="https://github.com/Scramblrrrr.png?size=96" width="48" height="48" alt="Scramblrrrr" title="Scramblrrrr"></a>
<a href="https://github.com/kzorin52"><img src="https://github.com/kzorin52.png?size=96" width="48" height="48" alt="kzorin52" title="kzorin52"></a>
<a href="https://github.com/Superseabas"><img src="https://github.com/Superseabas.png?size=96" width="48" height="48" alt="Superseabas" title="Superseabas"></a>
<a href="https://github.com/TideOPL"><img src="https://github.com/TideOPL.png?size=96" width="48" height="48" alt="TideOPL" title="TideOPL"></a>
<a href="https://github.com/trvxoo-glitch"><img src="https://github.com/trvxoo-glitch.png?size=96" width="48" height="48" alt="trvxoo-glitch" title="trvxoo-glitch"></a>
<a href="https://github.com/vgpastor"><img src="https://github.com/vgpastor.png?size=96" width="48" height="48" alt="vgpastor" title="vgpastor"></a>
<a href="https://github.com/yinx080"><img src="https://github.com/yinx080.png?size=96" width="48" height="48" alt="yinx080" title="yinx080"></a>
<a href="https://github.com/QRMOE"><img src="https://github.com/QRMOE.png?size=96" width="48" height="48" alt="QRMOE" title="QRMOE"></a>
<a href="https://github.com/ThiagoShade"><img src="https://github.com/ThiagoShade.png?size=96" width="48" height="48" alt="ThiagoShade" title="ThiagoShade"></a>
<a href="https://github.com/yasaiiko"><img src="https://github.com/yasaiiko.png?size=96" width="48" height="48" alt="yasaiiko" title="yasaiiko"></a>
</p>

And thanks to everyone who tested a game or reported a bug in the [game test issues](https://github.com/simnJS/AnyPS5/issues?q=is%3Aissue+label%3A%22game+test%22). AnyKyty also stands on the work of every [AnyPS5 contributor](https://github.com/boykopovar/AnyPS5/graphs/contributors) and of [KytyPS5](https://github.com/KytyPS5/KytyPS5/graphs/contributors). Your first merged pull request adds you here.

## Credits and licence

<p><a href="https://hangarai.dev"><img src="https://hangarai.dev/logo.svg" alt="HangarAI" height="20" align="absmiddle"></a> AnyKyty is partly built, with <a href="https://hangarai.dev">HangarAI</a> — a team of Claude Code and Codex agents that plans, codes in parallel and lands checked work together. The maintainers use it to triage issues, review pull requests, measure and integrate; much of the code comes from the contributors in the history.</p>

AnyKyty is built on two projects. **[AnyPS5](https://github.com/boykopovar/AnyPS5)** by boykopovar and its contributors gives the relinker and every system library; its own README is [upstream](https://github.com/boykopovar/AnyPS5#readme). **[KytyPS5](https://github.com/KytyPS5/KytyPS5)**, built on Kyty by InoriRus, gives the graphics core, which is maintained in this repository under `core/kyty`.

AnyPS5 and the Kyty core are distributed under the GNU General Public License version 2 ([LICENSE](LICENSE)); the original Kyty code by InoriRus is MIT. File by file origin and licences: [docs/dev/THIRD_PARTY_KYTY.md](docs/dev/THIRD_PARTY_KYTY.md).

AnyKyty is for interoperability, research, preservation and compatibility. It does not include, distribute or require copyrighted software, firmware, keys or proprietary libraries, and no game is provided: use only games you own and dumped yourself, as the law where you live allows. It is an independent project, not affiliated with, authorised or endorsed by Sony Interactive Entertainment. "PlayStation" and "PS5" are trademarks of Sony Interactive Entertainment Inc.
