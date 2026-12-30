import argparse
from collections import deque
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

tk = None
filedialog = None
ttk = None


def _ensure_tk():
    global tk, filedialog, ttk
    if tk is None:
        import tkinter as _tk
        from tkinter import filedialog as _filedialog, ttk as _ttk
        tk = _tk
        filedialog = _filedialog
        ttk = _ttk


BG = "#101821"
PANEL = "#192632"
TEXT = "#eff6fd"
MUTED = "#a7bbcd"
TRACK = "#304352"
COLORS = ("#54c3ee", "#60d7a9", "#ffae73", "#c792ea")
SERIES = ("compute", "graphics", "pipelines", "libraries")
LABELS = ("Compute modules", "Graphics modules", "Vulkan pipelines", "Queued work")
GIB = 1024 ** 3
PROGRESS = "precook-progress "
SAVED = re.compile(r"Vulkan pipeline cache: saved ([\d.]+) MB")
COMPILE_RE = re.compile(r"\[kyty-pipeline-compile\] kind=(\S+)\s+(.+?)(?=\s+words=|\s+ms=).*?\bms=([0-9]+(?:\.[0-9]+)?)(?=\s|$)")
MAX_WORKERS = 32
MAX_DRIVER_JOBS = 12 if os.name == "nt" else 6
READ_CHUNK_BYTES = 65536
MAX_PARTIAL_BYTES = 65536
MAX_REPLAY_WINDOW = 1800

PASS_MODES = {
    "Full (All)": [],
    "Ready-to-Play": ["--ready-to-play"],
    "Ready-to-Play (Compute)": ["--ready-to-play", "--stage", "compute"],
    "Ready-to-Play (Graphics)": ["--ready-to-play", "--stage", "graphics"],
    "Global + Chunk0": ["--max-tier", "1", "--archive-order"],
    "Compute only": ["--stage", "compute"],
    "Graphics only": ["--stage", "graphics"],
}


def _driver_cli_section(cli_text):
    start = -1
    marker_len = 0
    for marker in ("add_parser('driver'", 'add_parser("driver"'):
        index = cli_text.find(marker)
        if index != -1 and (start == -1 or index < start):
            start = index
            marker_len = len(marker)
    if start == -1:
        return ""
    tail = cli_text[start + marker_len:]
    end = len(tail)
    for stop in ("add_parser(", "parse_args(", "\ndef "):
        index = tail.find(stop)
        if index != -1 and index < end:
            end = index
    return cli_text[start:start + marker_len + end]


def _strip_python_comment(line):
    quote = None
    escaped = False
    for index, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "#":
            return line[:index]
    return line


def _driver_flags_and_lock(cli_text):
    section = _driver_cli_section(cli_text)
    if not section:
        return set(), False
    cleaned = "\n".join(_strip_python_comment(raw_line) for raw_line in section.splitlines())
    flags = set()
    gpu_lock_required = False
    pos = 0
    while True:
        idx = cleaned.find(".add_argument(", pos)
        if idx == -1:
            break
        start = idx + len(".add_argument(")
        depth = 1
        quote = None
        escaped = False
        end = start
        while end < len(cleaned) and depth > 0:
            ch = cleaned[end]
            if escaped:
                escaped = False
            elif quote is not None:
                if ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
            else:
                if ch in ("'", '"'):
                    quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            end += 1
        call_body = cleaned[start:end - 1 if depth == 0 else end]
        call_flags = re.findall(r"""['"](--[a-z0-9-]+)['"]""", call_body)
        flags.update(call_flags)
        if "--gpu-lock" in call_flags and re.search(r"\brequired\s*=\s*True\b", call_body):
            gpu_lock_required = True
        pos = end
    return flags, gpu_lock_required


def available_pass_modes(cli_text):
    flags, gpu_lock_required = _driver_flags_and_lock(cli_text)
    modes = ["Full (All)"]
    required_driver_flags = {"--title", "--version", "--workers", "--driver-jobs", "--budget"}
    if gpu_lock_required or not required_driver_flags.issubset(flags):
        return modes
    has_ready = "--ready-to-play" in flags
    has_stage = "--stage" in flags
    if has_ready:
        modes.append("Ready-to-Play")
        if has_stage:
            modes.append("Ready-to-Play (Compute)")
            modes.append("Ready-to-Play (Graphics)")
    if "--max-tier" in flags and "--archive-order" in flags:
        modes.append("Global + Chunk0")
    if has_stage:
        modes.append("Compute only")
        modes.append("Graphics only")
    return modes


def supports_compute_binaries(cli_text):
    flags, _ = _driver_flags_and_lock(cli_text)
    return "--compute-binaries" in flags


def read_precache_cli_text(cli_path=None):
    target = precache_cli() if cli_path is None else Path(cli_path)
    try:
        return target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _format_finish(remaining):
    if not _is_finite_number(remaining) or remaining < 0:
        return "-"
    try:
        return (datetime.now() + timedelta(seconds=remaining)).strftime("%H:%M")
    except (OverflowError, ValueError):
        return "-"


def _stop_signal_exists(stop_directory, stop_signal):
    if not stop_directory or stop_signal is None:
        return False
    try:
        return bool(stop_signal.exists())
    except OSError:
        return False


def duration(seconds):
    if not _is_finite_number(seconds):
        return "-"
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s"


def progress_phase(sample, done, total):
    if sample["scanning"]:
        return f"Reading manifests    {done:,} / {total:,}"
    if not total or done < total:
        return f"Building modules and pipelines    {done:,} / {total:,}"

    queued = sample.get("queued")
    running = sample["running"]
    if queued == 0 and running == 0:
        return "Saving the Vulkan cache"
    workers = f"{running:,} assigned to workers"
    remaining = f"{queued:,} queued · {workers}" if queued is not None else workers
    return f"Finishing pipeline work    {remaining}"


def defaults():
    root = Path(__file__).resolve().parents[2]
    name = "kyty_precache.exe" if os.name == "nt" else "kyty_precache"
    primary = root / "build-windows" / "precache-tool" / name
    candidates = (primary, root / "build-kyty" / "precache-tool" / name, root / "build" / "precache-tool" / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return primary


def precache_cli():
    return Path(__file__).resolve().with_name("precache")


def build_cook_command(binary, work, title, version, workers, jobs, limit, mode="Full (All)", compute_binaries=False):
    if mode not in PASS_MODES:
        raise ValueError(f"Unknown pass mode: {mode}")
    mode_flags = list(PASS_MODES[mode])
    if mode == "Full (All)":
        command = [str(binary), str(work), title, version, str(limit)]
        if compute_binaries:
            command.append("--compute-binaries")
        return command, False
    command = [
        sys.executable,
        str(precache_cli()),
        "--binary",
        str(binary),
        "driver",
        str(work),
        "--title",
        title,
        "--version",
        version,
        "--workers",
        str(workers),
        "--driver-jobs",
        str(jobs),
        "--budget",
        str(limit),
        *mode_flags,
    ]
    if compute_binaries and "--ready-to-play" not in mode_flags and "graphics" not in mode_flags:
        command.append("--compute-binaries")
    return command, True


def _emit(events, kind, value, run_id=None):
    if run_id is None:
        events.put((kind, value))
    else:
        events.put((run_id, kind, value))


def _is_ui_log_line(line):
    return bool(line.strip() == "kyty_precache: draining and saving" or SAVED.search(line) or COMPILE_RE.search(line))


def _parse_float(raw):
    try:
        return float(raw)
    except ValueError:
        return None


def _append_chunk_lines(partial, skipping_long, chunk):
    lines = []
    if skipping_long:
        nl = chunk.find(b"\n")
        if nl == -1:
            return lines, b"", True
        chunk = chunk[nl + 1:]
        skipping_long = False
    combined = partial + chunk
    parts = combined.split(b"\n")
    remainder = parts.pop()
    lines.extend(parts)
    if len(remainder) > MAX_PARTIAL_BYTES:
        return lines, b"", True
    return lines, remainder, False


def _file_identity(stat_result):
    if stat_result.st_ino or stat_result.st_dev:
        return (stat_result.st_ino, stat_result.st_dev)
    return None


def _trim_replay_samples(samples, latest_sec):
    if not _is_finite_number(latest_sec):
        return
    cutoff = latest_sec - MAX_REPLAY_WINDOW
    while len(samples) > 1:
        sec = samples[1].get("seconds", 0)
        if not _is_finite_number(sec) or sec > cutoff:
            break
        samples.popleft()


def latest_session_offset(path):
    offset = 0
    with path.open("rb") as stream:
        pos = 0
        partial = b""
        skipping_long = False
        while True:
            chunk = stream.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            base_pos = pos - len(partial)
            chunk_start = 0
            if skipping_long:
                nl = chunk.find(b"\n")
                if nl == -1:
                    pos += len(chunk)
                    continue
                chunk_start = nl + 1
                skipping_long = False
            combined = partial + chunk[chunk_start:]
            line_pos = base_pos if chunk_start == 0 else pos + chunk_start
            parts = combined.split(b"\n")
            partial = parts.pop()
            for raw in parts:
                if b"kyty_precache: GPU " in raw:
                    offset = line_pos
                line_pos += len(raw) + 1
            if len(partial) > MAX_PARTIAL_BYTES:
                partial = b""
                skipping_long = True
            pos += len(chunk)
        if partial and b"kyty_precache: GPU " in partial:
            offset = pos - len(partial)
    return offset


def watch_log_file(events, log_path, stop_flag, run_id=None):
    try:
        path = Path(log_path)
        while not path.is_file() and not stop_flag.is_set():
            time.sleep(0.25)
        if stop_flag.is_set():
            return
        start_offset = latest_session_offset(path)
        stream = path.open("rb")
        try:
            stream.seek(start_offset)
            pos = start_offset
            try:
                file_id = _file_identity(os.fstat(stream.fileno()))
            except OSError:
                file_id = None
            partial = b""
            skipping_long = False
            samples = deque()
            saved_logs = deque(maxlen=6)
            last_compile = None
            done_line = None
            done = False
            while True:
                chunk = stream.read(READ_CHUNK_BYTES)
                if not chunk:
                    break
                pos += len(chunk)
                raw_lines, partial, skipping_long = _append_chunk_lines(partial, skipping_long, chunk)
                for raw_line in raw_lines:
                    line = raw_line.rstrip(b"\r").decode("utf-8", errors="replace")
                    if line.startswith(PROGRESS):
                        try:
                            sample = json.loads(line[len(PROGRESS):])
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(sample, dict):
                            continue
                        sec = sample.get("seconds", 0)
                        if not _is_finite_number(sec):
                            continue
                        samples.append(sample)
                        _trim_replay_samples(samples, sec)
                    elif "kyty_precache: done" in line:
                        done = True
                        done_line = line.strip()
                    elif SAVED.search(line):
                        saved_logs.append(line.strip())
                    elif COMPILE_RE.search(line):
                        last_compile = line.strip()
            logs = list(saved_logs)
            if last_compile is not None:
                logs.append(last_compile)
            if done_line is not None:
                logs.append(done_line)
            if samples or logs:
                _emit(events, "replay", (list(samples), logs), run_id)
            if done:
                _emit(events, "watch_done", "Shader preparation finished", run_id)
                return
            while not stop_flag.is_set():
                try:
                    st = path.stat()
                    size = st.st_size
                    current_id = _file_identity(st)
                except OSError:
                    size = pos
                    current_id = file_id
                rotated = file_id is not None and current_id is not None and current_id != file_id
                if rotated:
                    try:
                        new_stream = path.open("rb")
                    except OSError:
                        time.sleep(0.25)
                        continue
                    stream.close()
                    stream = new_stream
                    try:
                        file_id = _file_identity(os.fstat(new_stream.fileno()))
                    except OSError:
                        file_id = current_id
                    pos = 0
                    partial = b""
                    skipping_long = False
                    _emit(events, "truncated", None, run_id)
                elif size < pos:
                    stream.seek(0)
                    pos = 0
                    partial = b""
                    skipping_long = False
                    _emit(events, "truncated", None, run_id)
                chunk = stream.read(READ_CHUNK_BYTES)
                if not chunk:
                    time.sleep(0.25)
                    continue
                pos += len(chunk)
                raw_lines, partial, skipping_long = _append_chunk_lines(partial, skipping_long, chunk)
                for raw_line in raw_lines:
                    line = raw_line.rstrip(b"\r").decode("utf-8", errors="replace")
                    if line.startswith(PROGRESS):
                        try:
                            sample = json.loads(line[len(PROGRESS):])
                        except json.JSONDecodeError:
                            sample = None
                        if isinstance(sample, dict):
                            _emit(events, "sample", sample, run_id)
                    elif "kyty_precache: done" in line:
                        _emit(events, "log", line.strip(), run_id)
                        _emit(events, "watch_done", "Shader preparation finished", run_id)
                        return
                    elif _is_ui_log_line(line):
                        _emit(events, "log", line.strip(), run_id)
        finally:
            try:
                stream.close()
            except OSError:
                pass
    except Exception as exc:
        _emit(events, "error", str(exc), run_id)


def find_title(work):
    manifest_dir = work / "_PipelineCache"
    stems = set()
    for manifest in manifest_dir.glob("*.kpm"):
        name = manifest.name.removesuffix(".kpm")
        for suffix in (".shared", ".compute", ".graphics"):
            name = name.removesuffix(suffix)
        if (manifest_dir / (name + ".code")).is_file() and "_" in name:
            stems.add(name)
    if len(stems) != 1:
        raise ValueError("Select a runtime folder with one matching manifest and .code pair under _PipelineCache.")
    return stems.pop().rsplit("_", 1)


def lock_cache(stream):
    if os.name == "nt":
        import msvcrt
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _tail_driver_log(driver_log, before_size, tail_stop, events, output, log_lock, run_id=None):
    stream = None
    file_id = None
    pos = before_size
    partial = b""
    skipping_long = False

    def emit_line(raw_line):
        line = raw_line.rstrip(b"\r").decode("utf-8", errors="replace")
        with log_lock:
            try:
                output.write(line + "\n")
                output.flush()
            except OSError:
                pass
        if line.startswith(PROGRESS):
            try:
                sample = json.loads(line[len(PROGRESS):])
            except json.JSONDecodeError:
                sample = None
            if isinstance(sample, dict):
                _emit(events, "sample", sample, run_id)
        elif _is_ui_log_line(line):
            _emit(events, "log", line.strip(), run_id)

    def drain_once(final=False):
        nonlocal stream, file_id, pos, partial, skipping_long
        try:
            if not driver_log.is_file():
                return
            st = driver_log.stat()
            size = st.st_size
            current_id = _file_identity(st)
            if stream is None:
                stream = driver_log.open("rb")
                try:
                    fst = os.fstat(stream.fileno())
                    file_id = _file_identity(fst)
                    open_size = fst.st_size
                except OSError:
                    file_id = current_id
                    open_size = size
                start = 0 if open_size < before_size else before_size
                stream.seek(start)
                pos = start
            elif file_id is not None and current_id is not None and current_id != file_id:
                new_stream = driver_log.open("rb")
                stream.close()
                stream = new_stream
                try:
                    file_id = _file_identity(os.fstat(new_stream.fileno()))
                except OSError:
                    file_id = current_id
                pos = 0
                partial = b""
                skipping_long = False
            elif size < pos:
                stream.seek(0)
                pos = 0
                partial = b""
                skipping_long = False
        except OSError:
            return
        while True:
            try:
                chunk = stream.read(READ_CHUNK_BYTES)
            except OSError:
                return
            if not chunk:
                break
            pos += len(chunk)
            raw_lines, partial, skipping_long = _append_chunk_lines(partial, skipping_long, chunk)
            for raw_line in raw_lines:
                emit_line(raw_line)
            if not final and (len(chunk) < READ_CHUNK_BYTES or tail_stop.is_set()):
                return
        if final and partial and not skipping_long:
            emit_line(partial)
            partial = b""

    try:
        while not tail_stop.is_set():
            drain_once(final=False)
            tail_stop.wait(0.25)
        drain_once(final=True)
    finally:
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _reset_proc_holder(proc_holder):
    if proc_holder is None:
        return
    with proc_holder["lock"]:
        proc_holder["proc"] = None
        proc_holder["stop_requested"] = False
        proc_holder["signaled"] = False


def _stop_requested(proc_holder, stop_signal):
    if proc_holder is not None:
        with proc_holder["lock"]:
            if proc_holder.get("stop_requested"):
                return True
    if stop_signal is None:
        return False
    try:
        return stop_signal.exists()
    except OSError:
        return False


def _set_proc_handle(proc_holder, proc):
    if proc_holder is None:
        return
    should_signal = False
    with proc_holder["lock"]:
        proc_holder["proc"] = proc
        if proc is None:
            proc_holder["signaled"] = False
        elif proc_holder.get("stop_requested") and not proc_holder.get("signaled") and os.name != "nt":
            proc_holder["signaled"] = True
            should_signal = True
    if should_signal and proc.poll() is None:
        try:
            proc.send_signal(signal.SIGINT)
        except (OSError, ValueError):
            pass


def _signal_proc_stop(proc_holder):
    if proc_holder is None:
        return False
    with proc_holder["lock"]:
        proc_holder["stop_requested"] = True
        proc = proc_holder.get("proc")
        if proc is None or proc_holder.get("signaled") or os.name == "nt":
            return False
        proc_holder["signaled"] = True
    if proc.poll() is not None:
        return False
    try:
        proc.send_signal(signal.SIGINT)
        return True
    except (OSError, ValueError):
        return False


def cook(events, params, stop_signal, run_id=None, proc_holder=None):
    binary, work, title, version, workers, jobs, limit, log, mode, compute_binaries = params
    try:
        with (work / "_PipelineCache" / ".precook.lock").open("a+b") as lock:
            try:
                lock_cache(lock)
            except OSError as exc:
                raise OSError("Shader preparation already has this cache open.") from exc
            env = os.environ.copy()
            env.pop("ANYPS5_NO_SHADER_CACHE", None)
            env.update(KYTY_PRECACHE_CPUS=str(2 * workers), KYTY_PRECACHE_DRIVER_JOBS=str(jobs),
                       KYTY_PRECACHE_STOP_MARKER=str(stop_signal), KYTY_SHADER_CACHE="1",
                       KYTY_PIPELINE_MANIFEST="1", KYTY_RECORD_PIPELINE_MANIFEST="0",
                       KYTY_GRAPHICS_DEBUG_DUMP="0")
            command, use_cli = build_cook_command(
                binary, work, title, version, workers, jobs, limit, mode=mode, compute_binaries=compute_binaries
            )
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            if use_cli:
                driver_log = work / "driver.log"
                if log.resolve() == driver_log.resolve():
                    raise ValueError("Log path cannot match driver.log in CLI pass modes.")
                try:
                    before_size = driver_log.stat().st_size if driver_log.is_file() else 0
                except OSError:
                    before_size = 0
                tail_stop = threading.Event()
                log_lock = threading.Lock()
                with log.open("x", encoding="utf-8") as output:
                    with log_lock:
                        output.write(f"{datetime.now().isoformat()} title={title} version={version} "
                                     f"mode={mode} compute_binaries={compute_binaries} workers={workers} "
                                     f"driver_jobs={jobs} limit={limit}\n")
                        output.flush()
                    tailer = threading.Thread(
                        target=_tail_driver_log,
                        args=(driver_log, before_size, tail_stop, events, output, log_lock, run_id),
                        daemon=True,
                    )
                    tailer.start()
                    cancelled = False
                    status = 130
                    try:
                        if _stop_requested(proc_holder, stop_signal):
                            cancelled = True
                        else:
                            try:
                                with subprocess.Popen(command, cwd=work, env=env, stdout=subprocess.PIPE,
                                                      stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                                                      creationflags=flags) as proc:
                                    _set_proc_handle(proc_holder, proc)
                                    for line in proc.stdout:
                                        with log_lock:
                                            output.write(line)
                                            output.flush()
                                        if _is_ui_log_line(line):
                                            _emit(events, "log", line.strip(), run_id)
                                    status = proc.wait()
                            finally:
                                _set_proc_handle(proc_holder, None)
                    finally:
                        tail_stop.set()
                        tailer.join()
                    with log_lock:
                        output.write(f"precook-exit {status}\n")
                        output.flush()
                _emit(events, "exit", status if not cancelled else 130, run_id)
                return
            with log.open("x", encoding="utf-8") as output:
                output.write(f"{datetime.now().isoformat()} title={title} version={version} "
                             f"mode={mode} compute_binaries={compute_binaries} workers={workers} "
                             f"driver_jobs={jobs} limit={limit}\n")
                output.flush()
                if _stop_requested(proc_holder, stop_signal):
                    output.write("precook-exit 130\n")
                    output.flush()
                    _emit(events, "exit", 130, run_id)
                    return
                try:
                    with subprocess.Popen(command, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          encoding="utf-8", errors="replace", creationflags=flags) as proc:
                        _set_proc_handle(proc_holder, proc)
                        for line in proc.stdout:
                            output.write(line)
                            output.flush()
                            if line.startswith(PROGRESS):
                                try:
                                    sample = json.loads(line[len(PROGRESS):])
                                except json.JSONDecodeError:
                                    sample = None
                                if isinstance(sample, dict):
                                    _emit(events, "sample", sample, run_id)
                            elif _is_ui_log_line(line):
                                _emit(events, "log", line.strip(), run_id)
                        status = proc.wait()
                finally:
                    _set_proc_handle(proc_holder, None)
                output.write(f"precook-exit {status}\n")
            _emit(events, "exit", status, run_id)
    except Exception as exc:
        _emit(events, "error", str(exc), run_id)


class Dashboard:
    def __init__(self, app, args):
        _ensure_tk()
        self.app = app
        self.args = args
        cli_text = read_precache_cli_text()
        self.supported_modes = available_pass_modes(cli_text)
        self.binaries_supported = supports_compute_binaries(cli_text)
        self.events = queue.SimpleQueue()
        self.run_id = 0
        self.samples = deque()
        self.batches = deque(maxlen=6)
        self.milestones = {}
        self.sample = None
        self.active = False
        self.closing = False
        self.watching = False
        self.watch_stop = threading.Event()
        self.peak_queued = 0
        self.queued_samples = deque()
        self.stop_directory = None
        self.log = None
        self.proc_holder = {"proc": None, "stop_requested": False, "signaled": False, "lock": threading.Lock()}

        app.title("AnyPS5 Shader Preparation")
        app.geometry("1090x780")
        app.minsize(960, 750)
        app.configure(bg=BG)
        app.protocol("WM_DELETE_WINDOW", self.close)
        app.columnconfigure(0, weight=1)
        app.rowconfigure(1, weight=1)

        control = self.panel(app)
        control.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")
        control.columnconfigure(1, weight=1)
        self.work = tk.StringVar(value=str(args.work or ""))
        self.label(control, "Runtime folder").grid(row=0, column=0, padx=(14, 10), pady=12)
        self.path_entry = ttk.Entry(control, textvariable=self.work)
        self.path_entry.grid(row=0, column=1, pady=12, sticky="ew")
        self.browse_button = ttk.Button(control, text="Browse…", command=self.browse)
        self.browse_button.grid(row=0, column=2, padx=(8, 12))
        self.worker_count = tk.StringVar(value=str(args.workers))
        self.driver_jobs = tk.StringVar(value=str(args.jobs))
        self.spinners = []
        for column, title, setting, maximum in ((3, "Workers", self.worker_count, MAX_WORKERS),
                                                 (5, "Driver jobs", self.driver_jobs, MAX_DRIVER_JOBS)):
            self.label(control, title).grid(row=0, column=column, padx=(0, 5))
            spin = ttk.Spinbox(control, from_=1, to=maximum, textvariable=setting, width=3)
            spin.grid(row=0, column=column + 1, padx=(0, 14))
            self.spinners.append(spin)
        self.start_button = ttk.Button(control, text="Prepare shaders", command=self.start)
        self.start_button.grid(row=0, column=7, padx=(0, 12))
        self.stop_button = ttk.Button(control, text="Stop and save", command=self.stop, state="disabled")
        self.stop_button.grid(row=0, column=8, padx=(0, 14))

        initial_mode = args.mode if args.mode in self.supported_modes else self.supported_modes[0]
        self.mode = tk.StringVar(value=initial_mode)
        self._user_compute_binaries = bool(args.compute_binaries)
        self.compute_binaries = tk.BooleanVar(value=self._user_compute_binaries)
        self.label(control, "Pass mode").grid(row=1, column=0, padx=(14, 10), pady=(0, 10))
        self.mode_combo = ttk.Combobox(control, textvariable=self.mode, values=self.supported_modes,
                                       state="readonly", width=24)
        self.mode_combo.grid(row=1, column=1, pady=(0, 10), sticky="w")
        self.mode_combo.bind("<<ComboboxSelected>>", lambda _event: self.set_controls())
        self.binaries_check = tk.Checkbutton(
            control, text="Save compute binaries", variable=self.compute_binaries,
            command=self._on_binaries_toggle,
            bg=PANEL, fg=TEXT, selectcolor=BG, activebackground=PANEL, activeforeground=TEXT,
            highlightthickness=0, bd=0, font=("Segoe UI", 10),
            state="normal" if self.binaries_supported else "disabled",
        )
        self.binaries_check.grid(row=1, column=2, columnspan=4, padx=(8, 12), pady=(0, 10), sticky="w")

        columns = tk.Frame(app, bg=BG)
        columns.grid(row=1, column=0, sticky="nsew", padx=20)
        columns.columnconfigure(0, weight=3)
        columns.columnconfigure(1, weight=4)
        columns.rowconfigure(1, weight=1)
        columns.rowconfigure(2, weight=1)

        header = self.panel(columns)
        header.grid(row=0, column=0, columnspan=2, pady=(0, 10), sticky="nsew")
        header.columnconfigure(1, weight=1)
        self.percent = self.label(header, "0%", size=42, bold=True, color=COLORS[0])
        self.percent.grid(row=0, column=0, rowspan=2, padx=14, pady=8, sticky="w")
        self.phase = self.label(header, "Ready to prepare shaders", size=15, bold=True)
        self.phase.grid(row=0, column=1, columnspan=2, pady=(13, 0), padx=(0, 16), sticky="sw")
        self.run_title = self.label(header, "", color=MUTED)
        self.run_title.grid(row=1, column=1, pady=(0, 10), sticky="nw")
        self.timing = self.label(header, "Elapsed -    Remaining -    Finish -", color=MUTED)
        self.timing.grid(row=1, column=2, sticky="ne", padx=16, pady=(0, 10))
        self.total = self.bar(header)
        self.total.grid(row=2, column=0, columnspan=3, padx=14, pady=(0, 13), sticky="ew")

        kinds = self.section(columns, "Work remaining", 1, 0)
        self.category = {}
        for name, text, color in zip(SERIES, LABELS, COLORS):
            line = tk.Frame(kinds, bg=PANEL)
            line.pack(fill="x", padx=14, pady=(4, 1))
            self.label(line, text, color=color, bold=True).pack(side="left")
            counts = self.label(line, "-", color=MUTED)
            counts.pack(side="right")
            bar = self.bar(kinds, height=6)
            bar.pack(fill="x", padx=14, pady=(0, 1))
            rate = self.label(kinds, "-", color=MUTED, size=9)
            rate.pack(anchor="w", padx=14)
            self.category[name] = (counts, bar, rate)

        chart = self.section(columns, "Throughput over the last 30 minutes", 1, 1)
        legend = tk.Frame(chart, bg=PANEL)
        legend.pack(fill="x", padx=14)
        for text, color in zip(("Compute", "Graphics", "Pipelines", "Queued"), COLORS):
            self.label(legend, text, color=color, size=9).pack(side="left", padx=(0, 12))
        self.chart = tk.Canvas(chart, bg=PANEL, bd=0, highlightthickness=0, height=130)
        self.chart.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.chart.bind("<Configure>", lambda _event: self.draw_chart())

        live = self.section(columns, "System and compiler load", 2, 0)
        self.activity = self.label(live, "Waiting for shader preparation", size=13, bold=True)
        self.activity.pack(anchor="w", padx=14)
        self.ram = self.label(live, "Available RAM -", color=MUTED)
        self.ram.pack(anchor="w", padx=14, pady=(8, 1))
        self.ram_bar = self.bar(live, height=6)
        self.ram_bar.pack(fill="x", padx=14)
        self.cpu = self.label(live, "CPU -", color=MUTED)
        self.cpu.pack(anchor="w", padx=14, pady=(8, 1))
        self.cpu_bar = self.bar(live, height=6)
        self.cpu_bar.pack(fill="x", padx=14)
        self.memory = self.label(live, "", color=MUTED, size=9)
        self.memory.pack(anchor="w", padx=14, pady=(6, 2))
        self.current_shader = self.label(live, "Last compiled: -", color=COLORS[3], size=9)
        self.current_shader.pack(anchor="w", padx=14, pady=(0, 6))

        reports = tk.Frame(columns, bg=BG)
        reports.grid(row=2, column=1, padx=(5, 0), pady=(0, 10), sticky="nsew")
        reports.columnconfigure((0, 1), weight=1)
        reports.rowconfigure(0, weight=1)
        batch = self.section(reports, "Recent batches", 0, 0)
        events = self.section(reports, "Milestones", 0, 1)
        self.batch_text = self.label(batch, "", size=9, color=MUTED)
        self.batch_text.configure(justify="left")
        self.batch_text.pack(anchor="w", padx=14, pady=(0, 10))
        self.event_text = self.label(events, "", size=9)
        self.event_text.configure(justify="left")
        self.event_text.pack(anchor="w", padx=14, pady=(0, 10))

        footer = self.label(app, "", color=MUTED, size=9)
        footer.grid(row=2, column=0, padx=20, pady=(0, 12), sticky="w")
        self.footer = footer
        self.set_controls()
        self.app.after(160, self.poll)
        if args.watch_log is not None:
            self.app.after(0, self.start_watch)
        elif args.start:
            self.app.after(0, self.start)

    @staticmethod
    def panel(parent):
        return tk.Frame(parent, bg=PANEL, highlightbackground=TRACK, highlightthickness=1)

    @staticmethod
    def label(parent, text, *, size=10, bold=False, color=TEXT):
        return tk.Label(parent, text=text, font=("Segoe UI", size, "bold" if bold else "normal"),
                        bg=parent.cget("bg"), fg=color, borderwidth=0, anchor="w")

    def section(self, parent, caption, row, column):
        panel = self.panel(parent)
        panel.grid(row=row, column=column, padx=(0, 5) if column == 0 else (5, 0),
                   pady=(0, 10) if parent.master == self.app else 0, sticky="nsew")
        self.label(panel, caption, size=12, bold=True).pack(anchor="w", padx=14, pady=(9, 5))
        return panel

    @staticmethod
    def bar(parent, height=11):
        bar = tk.Canvas(parent, bg=TRACK, height=height, bd=0, highlightthickness=0)
        bar.bind("<Configure>", lambda _event: Dashboard.paint_bar(bar, *getattr(bar, "value", (0, COLORS[0]))))
        return bar

    @staticmethod
    def paint_bar(bar, value, color):
        bar.value = (value, color)
        bar.delete("fill")
        bar.create_rectangle(0, 0, bar.winfo_width() * min(1.0, max(0.0, value)), bar.winfo_height(),
                             fill=color, outline="", tags="fill")

    def browse(self):
        if selected := filedialog.askdirectory(initialdir=self.work.get() or None):
            self.work.set(selected)

    def start(self):
        try:
            if not self.work.get().strip():
                raise ValueError("Select the runtime folder first.")
            work = Path(self.work.get()).expanduser().resolve(strict=True)
            binary = self.args.binary.expanduser().resolve(strict=True)
            if not binary.is_file():
                raise ValueError("Select the native kyty_precache executable with --binary.")
            title, version = find_title(work)
            workers, jobs = int(self.worker_count.get()), int(self.driver_jobs.get())
            if not 1 <= workers <= MAX_WORKERS or not 1 <= jobs <= min(workers, MAX_DRIVER_JOBS):
                raise ValueError(
                    f"Use 1–{MAX_WORKERS} workers and 1–{MAX_DRIVER_JOBS} driver jobs, with jobs at most equal to workers."
                )
            log = self.args.log or work / f"precook-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
            log = log.expanduser().resolve()
            if self.mode.get() != "Full (All)" and log == (work / "driver.log").resolve():
                raise ValueError("Log path cannot match driver.log in CLI pass modes.")
        except (OSError, ValueError) as exc:
            self.phase.config(text=str(exc))
            return

        self.log = log
        self.run_id += 1
        while True:
            try:
                self.events.get_nowait()
            except queue.Empty:
                break
        self.stop_directory = tempfile.TemporaryDirectory(prefix="kyty-precook-")
        self.stop_signal = Path(self.stop_directory.name) / "stop"
        _reset_proc_holder(getattr(self, "proc_holder", None))
        self.active = True
        self.samples.clear()
        self.batches.clear()
        self.milestones.clear()
        self.sample = None
        self.peak_queued = 0
        self.queued_samples.clear()
        self.phase.config(text="Opening the Vulkan cache")
        self.run_title.config(text=f"{title}  •  {version}  •  {self.mode.get()}")
        self.footer.config(text=str(log))
        self.percent.config(text="0%")
        self.paint_bar(self.total, 0, COLORS[0])
        self.batch_text.config(text="")
        self.event_text.config(text="")
        self.current_shader.config(text="Last compiled: -")
        self.set_controls()
        params = (binary, work, title, version, workers, jobs, self.args.limit, log,
                  self.mode.get(), self._binaries_enabled_for_mode())
        threading.Thread(
            target=cook,
            args=(self.events, params, self.stop_signal, self.run_id, self.proc_holder),
            daemon=False,
        ).start()

    def _binaries_compatible(self):
        mode = self.mode.get()
        if mode == "Full (All)":
            return True
        if mode == "Graphics only" or mode.startswith("Ready-to-Play"):
            return False
        return self.binaries_supported

    def _binaries_enabled_for_mode(self):
        return bool(self.compute_binaries.get()) and self._binaries_compatible()

    def _on_binaries_toggle(self):
        if self._binaries_compatible():
            self._user_compute_binaries = bool(self.compute_binaries.get())

    def start_watch(self):
        log_path = self.args.watch_log.expanduser().resolve()
        self.run_id += 1
        self.watching = True
        self.active = False
        self.samples.clear()
        self.batches.clear()
        self.milestones.clear()
        self.sample = None
        self.peak_queued = 0
        self.queued_samples.clear()
        label = self.args.label or log_path.parent.name
        self.work.set(str(log_path.parent))
        self.phase.config(text="Connecting to live precook log")
        self.run_title.config(text=f"Live monitor  •  {label}")
        self.footer.config(text=str(log_path))
        self.current_shader.config(text="Last compiled: -")
        self.set_controls()
        threading.Thread(
            target=watch_log_file, args=(self.events, log_path, self.watch_stop, self.run_id), daemon=True
        ).start()

    def set_controls(self):
        locked = self.active or self.watching
        for widget in (self.start_button, self.path_entry, self.browse_button, *self.spinners):
            widget.config(state="disabled" if locked else "normal")
        mode = self.mode.get()
        binaries_ok = self._binaries_compatible()
        if binaries_ok:
            if hasattr(self, "_user_compute_binaries"):
                self.compute_binaries.set(self._user_compute_binaries)
        elif mode in ("Ready-to-Play", "Ready-to-Play (Compute)") and self.binaries_supported:
            self.compute_binaries.set(True)
        else:
            self.compute_binaries.set(False)
        self.binaries_check.config(state="normal" if (not locked and binaries_ok) else "disabled")
        self.mode_combo.config(state="disabled" if locked else "readonly")
        self.stop_button.config(state="normal" if self.active else "disabled")

    def stop(self):
        if not self.active:
            return
        touch_error = None
        try:
            if not self.stop_signal.exists():
                self.stop_signal.touch()
        except OSError as exc:
            touch_error = exc
        _signal_proc_stop(getattr(self, "proc_holder", None))
        if touch_error is not None and os.name == "nt":
            self.phase.config(text=f"Cannot request stop: {touch_error}")
            return
        self.phase.config(text="Stopping and saving the cache")
        self.stop_button.config(state="disabled")

    def close(self):
        if self.watching:
            self.watch_stop.set()
            self.app.destroy()
        elif self.active:
            self.closing = True
            self.stop()
        else:
            self.app.destroy()

    def poll(self):
        destroyed = False
        try:
            for _ in range(250):
                try:
                    event = self.events.get_nowait()
                except queue.Empty:
                    break
                if len(event) == 3:
                    event_run_id, kind, value = event
                    if event_run_id != self.run_id:
                        continue
                else:
                    kind, value = event
                if kind == "replay":
                    samples, logs = value
                    last_sample = None
                    for sample in samples:
                        if not isinstance(sample, dict):
                            continue
                        try:
                            self.update_sample(sample, redraw=False, refresh=False)
                            last_sample = sample
                        except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError, OverflowError, OSError):
                            continue
                    if last_sample is not None:
                        try:
                            self.update_sample(last_sample, redraw=True, refresh=True, record=False)
                        except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError, OverflowError, OSError):
                            pass
                    last_compile = None
                    for line in logs:
                        if match := SAVED.search(line):
                            self.batches.appendleft(f"Cache saved · {match[1]} MB")
                        elif cm := COMPILE_RE.search(line):
                            last_compile = cm
                    if last_compile is not None:
                        ms = _parse_float(last_compile[3])
                        if ms is not None:
                            self.current_shader.config(
                                text=f"Last compiled: {last_compile[1]} {last_compile[2]} ({ms:.0f} ms)"
                            )
                    if self.batches:
                        self.batch_text.config(text="\n".join(self.batches))
                elif kind == "sample":
                    if isinstance(value, dict):
                        try:
                            self.update_sample(value)
                        except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError, OverflowError, OSError):
                            continue
                elif kind == "truncated":
                    self.samples.clear()
                    self.queued_samples.clear()
                    self.peak_queued = 0
                    self.sample = None
                    self.milestones.clear()
                    self.batches.clear()
                    self.event_text.config(text="")
                    self.batch_text.config(text="")
                    self.current_shader.config(text="Last compiled: -")
                elif kind == "watch_done":
                    self.watching = False
                    self.set_controls()
                    self.phase.config(text=value)
                    self.percent.config(text="100%")
                    self.paint_bar(self.total, 1, COLORS[1])
                    self.draw_chart()
                elif kind == "log":
                    if value == "kyty_precache: draining and saving":
                        if not _stop_signal_exists(self.stop_directory, getattr(self, "stop_signal", None)):
                            self.phase.config(text="Saving the Vulkan cache")
                    elif cm := COMPILE_RE.search(value):
                        ms = _parse_float(cm[3])
                        if ms is not None:
                            self.current_shader.config(
                                text=f"Last compiled: {cm[1]} {cm[2]} ({ms:.0f} ms)"
                            )
                    elif match := SAVED.search(value):
                        self.batches.appendleft(f"Cache saved · {match[1]} MB")
                        self.batch_text.config(text="\n".join(self.batches))
                else:
                    self.active = False
                    self.watching = False
                    if self.stop_directory is not None:
                        try:
                            self.stop_directory.cleanup()
                        except OSError:
                            pass
                        self.stop_directory = None
                    self.set_controls()
                    finish = {0: "Shader preparation complete", 124: "Preparation incomplete - see log",
                              130: "Preparation stopped and saved"}
                    status = finish.get(value, f"Preparation exited with code {value}") if kind == "exit" else value
                    self.phase.config(text=status)
                    if kind == "exit" and value == 0:
                        self.percent.config(text="100%")
                        self.paint_bar(self.total, 1, COLORS[1])
                    if self.closing:
                        destroyed = True
                        self.app.destroy()
                        return
        finally:
            if not destroyed:
                self.app.after(160, self.poll)

    def update_sample(self, sample, redraw=True, refresh=True, record=True):
        second = sample["seconds"]
        if not _is_finite_number(second):
            raise ValueError("non-finite seconds")
        base_counts = []
        for key in ("compute", "graphics", "pipelines"):
            pair = sample[key]
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                raise ValueError(f"invalid {key} count pair")
            c_done, c_total = pair[0], pair[1]
            if not (_is_finite_number(c_done) and _is_finite_number(c_total)):
                raise ValueError(f"non-finite {key} count")
            base_counts.append([c_done, c_total])
        scanning = bool(sample["scanning"])
        memory_paused = bool(sample["memory_paused"])
        queued_raw = sample.get("queued")
        if queued_raw is not None and not _is_finite_number(queued_raw):
            raise ValueError("non-finite queued")
        queued = queued_raw or 0
        if refresh:
            for num_key in ("running", "workers", "ram_free", "process_ram", "ram_total",
                            "system_cpu", "system_cores", "process_cpu", "failures"):
                if not _is_finite_number(sample[num_key]):
                    raise ValueError(f"non-finite {num_key}")
        done = sum(pair[0] for pair in base_counts)
        total = max(done, sum(pair[1] for pair in base_counts))
        had_peak = self.peak_queued > 0
        if total > 0 and done >= total and queued > 0 and not scanning:
            if queued > self.peak_queued:
                self.peak_queued = queued
            if record:
                self.queued_samples.append((second, queued))
                while len(self.queued_samples) > 1 and self.queued_samples[1][0] <= second - MAX_REPLAY_WINDOW:
                    self.queued_samples.popleft()
            q_done = max(0, self.peak_queued - queued)
            lib_pair = [q_done, self.peak_queued]
            fraction = q_done / self.peak_queued if self.peak_queued else 0.0
        elif total > 0 and done >= total and not scanning and had_peak and queued == 0:
            lib_pair = [self.peak_queued, self.peak_queued]
            fraction = 1.0
        else:
            self.peak_queued = 0
            self.queued_samples.clear()
            lib_pair = [0, 0]
            fraction = done / total if total else 0
        counts = [*base_counts, lib_pair]
        if record:
            self.samples.append((second, *(pair[0] for pair in counts)))
            while len(self.samples) > 1 and self.samples[1][0] <= second - MAX_REPLAY_WINDOW:
                self.samples.popleft()

        for name, boundary, message in (("half", .50, "50% of known work processed"),
                                        ("ninety", .90, "90% of known work processed")):
            if name not in self.milestones and fraction >= boundary and not scanning:
                self.milestones[name] = f"{duration(second)}   {message}"
        if memory_paused and "ram" not in self.milestones:
            self.milestones["ram"] = f"{duration(second)}   Memory pause"

        if record and (self.sample is None or second - self.sample["seconds"] >= 10):
            if self.sample is not None:
                deltas = [max(0, count - self.sample[key][0]) for key, (count, _) in zip(("compute", "graphics", "pipelines"), base_counts)]
                q_delta = (
                    max(0, (self.sample.get("queued") or 0) - queued)
                    if (total > 0 and done >= total and not scanning and (queued > 0 or had_peak))
                    else 0
                )
                if q_delta > 0 and deltas[0] + deltas[1] + deltas[2] == 0:
                    self.batches.appendleft(f"{duration(second)}   +{q_delta} queued items")
                else:
                    self.batches.appendleft(f"{duration(second)}   +{deltas[0]+deltas[1]} modules · +{deltas[2]} pipelines")
            self.sample = sample

        if not refresh:
            return

        self.percent.config(text=f"{min(99, int(fraction * 100))}%")
        self.paint_bar(self.total, min(.99, fraction), COLORS[3] if lib_pair[1] > 0 else COLORS[0])
        if not _stop_signal_exists(self.stop_directory, getattr(self, "stop_signal", None)):
            self.phase.config(text=progress_phase(sample, done, total))

        previous = next((point for point in reversed(self.samples) if point[0] <= second - 60), self.samples[0])
        span = second - previous[0]
        rates = [max(0, pair[0] - count) * 60 / span if span > 0 else 0
                 for pair, count in zip(counts, previous[1:])]
        if lib_pair[1] > 0 and queued > 0 and self.queued_samples:
            q_prev = next((pt for pt in reversed(self.queued_samples) if pt[0] <= second - 60), self.queued_samples[0])
            q_span = second - q_prev[0]
            q_rate_s = max(0, q_prev[1] - queued) / q_span if q_span > 0 else 0
            remaining = (queued / q_rate_s) if q_rate_s > 0 else None
        else:
            remaining = (total - done) * 60 / sum(rates[:3]) if sum(rates[:3]) and total > done and not scanning else None
        finish = _format_finish(remaining)
        self.timing.config(text=f"Elapsed  {duration(second)}    Remaining  {duration(remaining)}    Finish  {finish}")

        for name, color, (count, planned), rate in zip(SERIES, COLORS, counts, rates):
            label, bar, note = self.category[name]
            label.config(text=f"{count:,} / {planned:,}")
            self.paint_bar(bar, count / planned if planned else 0, color)
            remaining_item = max(0, planned - count)
            estimate = duration(remaining_item * 60 / rate if rate and remaining_item else None)
            note.config(text=f"{remaining_item:,} remaining    {rate:.0f}/min    ETA {estimate}")

        self.event_text.config(text="\n".join(reversed(self.milestones.values())))
        self.batch_text.config(text="\n".join(self.batches))
        self.activity.config(text=f"{sample['running']} active jobs on {sample['workers']} workers")
        self.ram.config(text=f"Available RAM {sample['ram_free']/GIB:.1f} GiB   ·   Precook {sample['process_ram']/GIB:.1f} GiB")
        if sample["ram_total"]:
            self.paint_bar(self.ram_bar, 1 - sample["ram_free"] / sample["ram_total"], COLORS[1])
        self.cpu.config(text=f"CPU {sample['system_cpu']:.0f}% of {sample['system_cores']} threads   ·   Precook {sample['process_cpu']:.0f}%")
        self.paint_bar(self.cpu_bar, sample["system_cpu"] / 100, COLORS[0])
        state = "Waiting for available memory" if sample["memory_paused"] else "Memory admission open"
        self.memory.config(text=f"{state}   ·   {sample['failures']} failed records")
        if redraw and (second % 4 == 1 or self.watching):
            self.draw_chart()

    def draw_chart(self):
        chart = self.chart
        chart.delete("all")
        w, h = chart.winfo_width(), chart.winfo_height()
        left, bottom = 36, max(22, h - 21)
        top, right = 7, max(left + 1, w - 19)
        latest = self.samples[-1][0] if self.samples else 0
        minutes = min(30, max(1, (latest + 59) // 60))
        for position in (0, 1 / 3, 2 / 3, 1):
            x = left + (right - left) * position
            seconds_ago = round(minutes * 60 * (1 - position))
            label = "Now" if position == 1 else f"−{seconds_ago // 60}m" if seconds_ago % 60 == 0 else f"−{seconds_ago}s"
            chart.create_text(x, bottom + 10, text=label, fill=MUTED)
        buckets = {}
        for point in self.samples:
            buckets[point[0] // min(15, minutes * 2)] = point
        points = []
        for before, after in zip(list(buckets.values()), list(buckets.values())[1:]):
            span = after[0] - before[0]
            if span <= 0:
                continue
            points.append((after[0], *(max(0, y - x) * 60 / span for x, y in zip(before[1:], after[1:]))))
        limit = max(4, max((value for point in points for value in point[1:]), default=0))
        for step in range(5):
            y = bottom - (bottom - top) * step / 4
            chart.create_line(left, y, right, y, fill=TRACK)
            chart.create_text(left - 7, y, text=f"{limit * step / 4:.0f}", fill=MUTED, anchor="e")
        if len(points) > 1:
            for i, color in enumerate(COLORS, 1):
                coords = []
                for point in points:
                    coords.extend((right - (latest - point[0]) * (right - left) / (60 * minutes),
                                   bottom - point[i] / limit * (bottom - top)))
                chart.create_line(coords, fill=color, width=2)


def main():
    parser = argparse.ArgumentParser(description="Prepare AnyPS5 Vulkan caches and monitor shader compilation.")
    cli_text = read_precache_cli_text()
    supported_modes = available_pass_modes(cli_text)
    default_mode = "Ready-to-Play" if "Ready-to-Play" in supported_modes else "Full (All)"
    parser.add_argument("--binary", type=Path, default=defaults())
    parser.add_argument("--work", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--limit", type=int, default=28_800, metavar="SECONDS")
    parser.add_argument("--mode", choices=supported_modes, default=default_mode)
    parser.add_argument("--compute-binaries", action="store_true", default=False)
    parser.add_argument("--no-compute-binaries", dest="compute_binaries", action="store_false")
    parser.add_argument("--watch-log", type=Path, help="Tail an active driver.log in read-only monitor mode")
    parser.add_argument("--label", default="", help="Label shown in the live monitor header")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    _ensure_tk()
    root = tk.Tk()
    Dashboard(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
