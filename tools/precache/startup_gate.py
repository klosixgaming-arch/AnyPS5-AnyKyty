import argparse
import os
if os.name != "nt":
    import fcntl
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path


COMPILE = re.compile(r"\[kyty-pipeline-compile\] kind=(\w+)")
REFUSED = "[kyty-pipeline-binary] refused"
LOADED = re.compile(r"Vulkan pipeline cache: loaded ([0-9.]+) MB")
INVALIDATED = "Vulkan pipeline cache: invalidating"
RELEASE = re.compile(r"\[kyty-startup\] manifest_release .*result=(\w+) elapsed_s=([0-9.]+)")
UNRESOLVED_ITEM = re.compile(r"\[kyty-startup\] unresolved_(\w+) .*reason=(\S+)")
UNRESOLVED = re.compile(r"\[kyty-startup\] unresolved modules=(\d+) graphics_dependencies=(\d+) unsupported=(\d+) "
                        r"unreadable=(\d+)")
STARTUP = re.compile(r"Pipeline manifest: startup modules (\d+) built, (\d+) cached, (\d+) failed; graphics pipelines "
                     r"(\d+) built, (\d+) known, (\d+) failed; compute pipelines (\d+) built, (\d+) cached, (\d+) failed")
STAMP = re.compile(r"#define KYTY_SHADER_STORE_STAMP (0x[0-9a-fA-F]+)ULL")
DROPPED_ENV = ("DISPLAY", "XAUTHORITY", "KYTY_SKIP_SHADERS", "KYTY_PIPELINE_COMPILE_AUDIT")


def link_tree(source, target):
    target.mkdir(parents=True)
    count = 0
    for entry in os.scandir(source):
        if entry.is_file(follow_symlinks=True):
            os.link(os.path.realpath(entry.path), target / entry.name)
            count += 1
    return count


def private_cache(source, target):
    target.mkdir(parents=True)
    binaries = 0
    for entry in os.scandir(source):
        path = Path(entry.path)
        if entry.name.endswith(".compute-v1"):
            binaries = link_tree(path.resolve(), target / entry.name)
        elif entry.is_symlink():
            os.symlink(os.readlink(path), target / entry.name)
        elif entry.is_file() and entry.name.endswith(".bin"):
            os.link(path, target / entry.name)
        elif entry.is_file():
            shutil.copy2(path, target / entry.name)
    return binaries


def cache_identity(cache):
    stems = [name[:-len(".shared.kpm")] for name in os.listdir(cache) if name.endswith(".shared.kpm")]
    if len(stems) != 1 or "_" not in stems[0]:
        raise ValueError(f"{cache}: expected exactly one <title>_<version>.shared.kpm")
    return tuple(stems[0].rsplit("_", 1))


def store_stamp(cache, title):
    root = Path(cache)
    pattern = re.compile(rf"^{re.escape(title)}(?:\.[0-9a-f]{{16}})?\.shaders$")
    candidates = [p for p in root.iterdir() if p.is_file() and pattern.match(p.name) and p.stat().st_size >= 8]
    if not candidates:
        target = root / f"{title}.shaders"
    else:
        target = max(candidates, key=lambda p: (p.stat().st_mtime_ns, p.name == f"{title}.shaders", p.stat().st_size))
    with open(target, "rb") as store:
        return f"0x{struct.unpack('<Q', store.read(8))[0]:016x}"


def tool_stamp(tool):
    match = STAMP.search((Path(tool) / "kytyShaderStoreStamp.h").read_text())
    return f"0x{int(match[1], 16):016x}" if match else None


def lock_state(path):
    with open(path, "a+") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe, fcntl.LOCK_UN)
            return "free"
        except BlockingIOError:
            pass
        try:
            fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(probe, fcntl.LOCK_UN)
            return "shared"
        except BlockingIOError:
            return "exclusive"


def summarize(log):
    summary = {"compiles": {}, "refused": 0, "loaded_mb": None, "invalidated": 0, "release": None, "elapsed": None,
               "unresolved_reasons": {}, "unresolved": None, "startup": None}
    with open(log, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if match := COMPILE.search(line):
                summary["compiles"][match[1]] = summary["compiles"].get(match[1], 0) + 1
            elif REFUSED in line:
                summary["refused"] += 1
            elif match := LOADED.search(line):
                summary["loaded_mb"] = float(match[1])
            elif INVALIDATED in line:
                summary["invalidated"] += 1
            elif match := RELEASE.search(line):
                summary["release"], summary["elapsed"] = match[1], float(match[2])
            elif match := UNRESOLVED_ITEM.search(line):
                key = (match[1], match[2])
                summary["unresolved_reasons"][key] = summary["unresolved_reasons"].get(key, 0) + 1
            elif match := UNRESOLVED.search(line):
                summary["unresolved"] = tuple(int(value) for value in match.groups())
            elif match := STARTUP.search(line):
                summary["startup"] = tuple(int(value) for value in match.groups())
    return summary


def verdict(summary, code, timed_out, tolerated, min_found, max_seconds):
    problems = []
    if timed_out:
        problems.append("timed out")
    elif code != 0:
        problems.append(f"exit {code}")
    compiles = sum(summary["compiles"].values())
    if compiles:
        kinds = ", ".join(f"{kind} {count}" for kind, count in sorted(summary["compiles"].items()))
        problems.append(f"{compiles} driver compilations ({kinds})")
    if summary["refused"]:
        problems.append(f"{summary['refused']} pipeline binaries refused")
    if summary["loaded_mb"] is None or summary["invalidated"]:
        problems.append("driver cache not loaded")
    untolerated = {key: count for key, count in summary["unresolved_reasons"].items() if key[1] not in tolerated}
    tolerated_compute = sum(count for (kind, reason), count in summary["unresolved_reasons"].items()
                            if kind == "compute" and reason in tolerated)
    if untolerated:
        problems.append("unresolved " + ", ".join(f"{kind} {reason} {count}"
                                                  for (kind, reason), count in sorted(untolerated.items())))
    if summary["release"] is None:
        problems.append("no manifest release")
    elif summary["release"] != "ready" and (untolerated or not summary["unresolved_reasons"]):
        problems.append(f"manifest released {summary['release']}")
    elif summary["elapsed"] > max_seconds:
        problems.append(f"release after {summary['elapsed']:.1f} s (limit {max_seconds} s)")
    if summary["unresolved"] is None or any(summary["unresolved"][1:]):
        problems.append(f"unresolved dependencies {summary['unresolved']}")
    if summary["startup"] is None:
        problems.append("no startup summary")
    else:
        built, _, _, graphics, known, graphics_failed, compute, cached, compute_failed = summary["startup"]
        if built or graphics or compute:
            problems.append(f"startup built {built} modules, {graphics} graphics and {compute} compute pipelines")
        if graphics_failed:
            problems.append(f"{graphics_failed} graphics pipelines failed")
        if compute_failed > tolerated_compute:
            problems.append(f"{compute_failed} compute pipelines failed")
        if known + cached < min_found:
            problems.append(f"only {known + cached} pipelines found (minimum {min_found})")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay a precooked pipeline cache without a window and count driver compilations")
    parser.add_argument("--tool", required=True, type=Path, help="directory holding kyty_precache and kytyShaderStoreStamp.h")
    parser.add_argument("--cache", required=True, type=Path, help="precooked _PipelineCache to replay (left untouched)")
    parser.add_argument("--game-env", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--nvcache", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--work", required=True, type=Path, help="new directory for the private copies and the log")
    parser.add_argument("--lock", required=True, type=Path, help="game lock, held shared by the caller")
    parser.add_argument("--tree", type=Path, help="source tree of the tool, for its HEAD")
    parser.add_argument("--tolerate", action="append", default=[], help="unresolved reason accepted at release")
    parser.add_argument("--min-found", type=int, default=1000)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args(argv)
    state = lock_state(args.lock)
    if state != "shared":
        print(f"startup gate: FAIL: the game lock is {state}; run under machine_slot then flock -s")
        return 1
    if args.work.exists():
        parser.error(f"{args.work} already exists")
    title, version = cache_identity(args.cache)
    stamp, built_for = store_stamp(args.cache, title), tool_stamp(args.tool)
    head = (subprocess.run(["git", "-C", str(args.tree), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                           text=True).stdout.strip() if args.tree else "unknown")
    print(f"startup gate: {title} {version}, store stamp {stamp}, tool stamp {built_for}, tool HEAD {head}")
    if stamp != built_for:
        print("startup gate: FAIL: the tool was not built for this store")
        return 1
    args.work.mkdir(parents=True)
    binaries = private_cache(args.cache, args.work / "_PipelineCache")
    env = {key: value for key, value in os.environ.items() if key not in DROPPED_ENV and not key.startswith("__GL_")}
    env.update({"__GL_SHADER_DISK_CACHE": "0",
                "KYTY_RT_EMULATION": env.get("KYTY_RT_EMULATION", "0"), "KYTY_RT_STATS": "0"})
    log = args.work / "gate.log"
    started = time.monotonic()
    timed_out = False
    with open(log, "w", encoding="utf-8") as out:
        process = subprocess.Popen([str(args.tool / "kyty_precache"), str(args.work), title, version,
                                    str(args.timeout)], env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            code = process.wait()
    summary = summarize(log)
    problems = verdict(summary, code, timed_out, set(args.tolerate), args.min_found, args.max_seconds)
    print(f"startup gate: {'FAIL' if problems else 'PASS'}: {binaries} pipeline binaries, driver cache "
          f"{summary['loaded_mb']} MB, release {summary['release']} after {summary['elapsed']} s, startup "
          f"{summary['startup']}, {time.monotonic() - started:.0f} s in all")
    for problem in problems:
        print(f"  {problem}")
    print(f"log: {log}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
