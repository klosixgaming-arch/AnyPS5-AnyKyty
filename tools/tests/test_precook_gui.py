import importlib.util
import json
import os
from pathlib import Path
import queue
import tempfile
import threading
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
GUI_PATH = ROOT / "tools" / "precache" / "precook_gui.py"


def load_gui(path=GUI_PATH):
    spec = importlib.util.spec_from_file_location("precook_gui_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PrecookGuiTests(unittest.TestCase):
    def setUp(self):
        self.gui = load_gui()

    def test_defaults_prefers_build_windows_and_falls_back_to_build(self):
        name = "kyty_precache.exe" if os.name == "nt" else "kyty_precache"
        primary = ROOT / "build-windows" / "precache-tool" / name
        kyty = ROOT / "build-kyty" / "precache-tool" / name
        alt = ROOT / "build" / "precache-tool" / name
        with mock.patch.object(Path, "is_file", side_effect=lambda p=None: False):
            self.assertEqual(self.gui.defaults(), primary)

        with mock.patch.object(Path, "is_file", lambda self_path: self_path == kyty):
            self.assertEqual(self.gui.defaults(), kyty)

        with mock.patch.object(Path, "is_file", lambda self_path: self_path == alt):
            self.assertEqual(self.gui.defaults(), alt)

    def test_available_pass_modes_tracks_driver_cli_flags(self):
        base_cli = (
            "prep.add_argument('--stage')\n"
            "gpu = commands.add_parser('driver')\n"
            "gpu.add_argument('--jobs', type=int)\n"
        )
        self.assertEqual(self.gui.available_pass_modes(base_cli), ["Full (All)"])
        self.assertFalse(self.gui.supports_compute_binaries(base_cli))

        tricky_cli = (
            "prep.add_argument('--stage')\n"
            "gpu = commands.add_parser('driver')\n"
            "gpu.add_argument('--title')\n"
            "gpu.add_argument('--version')\n"
            "gpu.add_argument('--workers')\n"
            "gpu.add_argument('--driver-jobs')\n"
            "gpu.add_argument('--budget')\n"
            "# gpu.add_argument('--ready-to-play')\n"
            "gpu.add_argument('--stage-libraries')\n"
            "other = commands.add_parser('other')\n"
            "other.add_argument('--stage')\n"
            "other.add_argument('--compute-binaries')\n"
        )
        self.assertEqual(self.gui.available_pass_modes(tricky_cli), ["Full (All)"])
        self.assertFalse(self.gui.supports_compute_binaries(tricky_cli))

        locked_cli = (
            "gpu = commands.add_parser('driver')\n"
            "gpu.add_argument('--title')\n"
            "gpu.add_argument('--version')\n"
            "gpu.add_argument('--workers')\n"
            "gpu.add_argument('--driver-jobs')\n"
            "gpu.add_argument('--budget')\n"
            "gpu.add_argument('--stage')\n"
            "gpu.add_argument('--gpu-lock', required=True)\n"
        )
        self.assertEqual(self.gui.available_pass_modes(locked_cli), ["Full (All)"])

        multiline_locked_cli = (
            "gpu = commands.add_parser('driver')\n"
            "gpu.add_argument('--title')\n"
            "gpu.add_argument('--version')\n"
            "gpu.add_argument('--workers')\n"
            "gpu.add_argument('--driver-jobs')\n"
            "gpu.add_argument('--budget')\n"
            "gpu.add_argument('--stage')\n"
            "gpu.add_argument(\n"
            "    '--gpu-lock',\n"
            "    required=True,\n"
            ")\n"
        )
        self.assertEqual(self.gui.available_pass_modes(multiline_locked_cli), ["Full (All)"])

        selective_cli = (
            "gpu = commands.add_parser('driver')\n"
            "gpu.add_argument('--title')\n"
            "gpu.add_argument('--version')\n"
            "gpu.add_argument('--workers')\n"
            "gpu.add_argument('--driver-jobs')\n"
            "gpu.add_argument('--budget')\n"
            "gpu.add_argument('--stage')\n"
            "gpu.add_argument('--max-tier')\n"
            "gpu.add_argument('--archive-order')\n"
            "gpu.add_argument('--compute-binaries')\n"
        )
        self.assertEqual(
            self.gui.available_pass_modes(selective_cli),
            ["Full (All)", "Global + Chunk0", "Compute only", "Graphics only"],
        )
        self.assertTrue(self.gui.supports_compute_binaries(selective_cli))

        full_cli = selective_cli + "gpu.add_argument('--ready-to-play')\n"
        self.assertEqual(
            self.gui.available_pass_modes(full_cli),
            [
                "Full (All)",
                "Ready-to-Play",
                "Ready-to-Play (Compute)",
                "Ready-to-Play (Graphics)",
                "Global + Chunk0",
                "Compute only",
                "Graphics only",
            ],
        )

    def test_build_cook_command_direct_and_cli_modes(self):
        binary = Path("/tmp/kyty_precache")
        work = Path("/tmp/runtime")
        cmd, use_cli = self.gui.build_cook_command(
            binary, work, "PPSA00001", "01.000.000", 4, 4, 1800,
            mode="Full (All)", compute_binaries=False,
        )
        self.assertFalse(use_cli)
        self.assertEqual(cmd, [str(binary), str(work), "PPSA00001", "01.000.000", "1800"])

        cmd, use_cli = self.gui.build_cook_command(
            binary, work, "PPSA00001", "01.000.000", 4, 4, 1800,
            mode="Full (All)", compute_binaries=True,
        )
        self.assertFalse(use_cli)
        self.assertEqual(cmd, [str(binary), str(work), "PPSA00001", "01.000.000", "1800", "--compute-binaries"])

        cmd, use_cli = self.gui.build_cook_command(
            binary, work, "PPSA00001", "01.000.000", 6, 4, 3600,
            mode="Global + Chunk0", compute_binaries=True,
        )
        self.assertTrue(use_cli)
        self.assertIn("driver", cmd)
        self.assertIn("--max-tier", cmd)
        self.assertIn("--archive-order", cmd)
        self.assertIn("--compute-binaries", cmd)

        for omit_mode in ("Ready-to-Play", "Graphics only"):
            cmd, use_cli = self.gui.build_cook_command(
                binary, work, "PPSA00001", "01.000.000", 4, 4, 1200,
                mode=omit_mode, compute_binaries=True,
            )
            self.assertTrue(use_cli)
            self.assertNotIn("--compute-binaries", cmd)

        with self.assertRaises(ValueError):
            self.gui.build_cook_command(
                binary, work, "PPSA00001", "01.000.000", 4, 4, 1200, mode="No Such Mode"
            )

    def test_progress_phase_reports_stage_library_queue(self):
        text = self.gui.progress_phase({"scanning": False, "queued": 120, "running": 4}, 50, 50)
        self.assertEqual(text, "Finishing pipeline work    120 queued · 4 assigned to workers")

        saving = self.gui.progress_phase({"scanning": False, "queued": 0, "running": 0}, 50, 50)
        self.assertEqual(saving, "Saving the Vulkan cache")

    def test_compile_regex_parses_last_compiled_shader(self):
        line = "[kyty-pipeline-compile] kind=graphics vs=abc ps=def words=120 ms=42.7"
        match = self.gui.COMPILE_RE.search(line)
        self.assertIsNotNone(match)
        self.assertEqual(match[1], "graphics")
        self.assertEqual(match[2], "vs=abc ps=def")
        self.assertEqual(match[3], "42.7")
        self.assertIsNone(self.gui.COMPILE_RE.search("[kyty-pipeline-compile] kind=compute 0x1 ms=."))
        self.assertIsNone(self.gui.COMPILE_RE.search("[kyty-pipeline-compile] kind=compute 0x1 ms=1.2.3"))

    def test_latest_session_offset_and_watch_log_file_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "driver.log"
            old_sample = json.dumps({"seconds": 1, "scanning": False, "running": 1, "queued": 2})
            new_sample = json.dumps({"seconds": 5, "scanning": False, "running": 0, "queued": 0})
            content = (
                "kyty_precache: GPU old\n"
                f"precook-progress {old_sample}\n"
                "kyty_precache: GPU new\n"
                f"precook-progress {new_sample}\n"
                "[kyty-pipeline-compile] kind=compute 0x1234 ms=18.2\n"
                "Vulkan pipeline cache: saved 12.5 MB\n"
                "kyty_precache: done\n"
            )
            log.write_text(content, encoding="utf-8")
            offset = self.gui.latest_session_offset(log)
            self.assertGreater(offset, 0)
            self.assertTrue(log.read_bytes()[offset:].startswith(b"kyty_precache: GPU new"))

            events = queue.SimpleQueue()
            stop_flag = threading.Event()
            self.gui.watch_log_file(events, log, stop_flag)

            items = []
            while True:
                try:
                    items.append(events.get_nowait())
                except queue.Empty:
                    break
            self.assertEqual(items[0][0], "replay")
            samples, logs = items[0][1]
            self.assertEqual(samples, [json.loads(new_sample)])
            self.assertTrue(any("[kyty-pipeline-compile]" in line for line in logs))
            self.assertTrue(any("saved 12.5 MB" in line for line in logs))
            self.assertEqual(items[1], ("watch_done", "Shader preparation finished"))

    def test_watch_log_partial_line_and_truncation_and_tail_drain(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "driver.log"
            log.write_text(
                "kyty_precache: GPU test\n"
                "precook-progress {\"seconds\": 1, \"scanning\": false, \"running\": 0, \"queued\": 1}\n"
                "precook-progress {\"seconds\":",
                encoding="utf-8",
            )
            events = queue.SimpleQueue()
            stop_flag = threading.Event()
            thread = threading.Thread(target=self.gui.watch_log_file, args=(events, log, stop_flag, 7), daemon=True)
            thread.start()
            seen = [events.get(timeout=3)]
            self.assertEqual(seen[0][1], "replay")
            with log.open("a", encoding="utf-8") as stream:
                stream.write(" 2, \"scanning\": false, \"running\": 0, \"queued\": 1}\n")
                stream.write("noisy ignored line\n")
                stream.flush()
            while True:
                item = events.get(timeout=3)
                seen.append(item)
                if item[0] == 7 and item[1] == "sample":
                    break
            log.write_text("kyty_precache: done\n", encoding="utf-8")
            thread.join(timeout=3)
            items = list(seen)
            while True:
                try:
                    items.append(events.get_nowait())
                except queue.Empty:
                    break
            self.assertFalse(any(it[1] == "log" and "noisy ignored line" in it[2] for it in items))
            self.assertTrue(any(it[0] == 7 and it[1] == "sample" and it[2]["seconds"] == 2 for it in items))
            self.assertTrue(any(it[0] == 7 and it[1] == "truncated" for it in items))
            self.assertTrue(any(it[0] == 7 and it[1] == "watch_done" for it in items))

            out_path = Path(tmp) / "mirrored.log"
            dlog = Path(tmp) / "tail.log"
            dlog.write_text(
                "first line\n"
                "[kyty-pipeline-compile] kind=compute 0x99 ms=12.4\n"
                "Vulkan pipeline cache: saved 3.5 MB\n",
                encoding="utf-8",
            )
            tevents = queue.SimpleQueue()
            tstop = threading.Event()
            tlock = threading.Lock()
            with out_path.open("w", encoding="utf-8") as out:
                tstop.set()
                self.gui._tail_driver_log(dlog, 0, tstop, tevents, out, tlock, run_id=3)
            mirrored = out_path.read_text(encoding="utf-8")
            self.assertIn("first line", mirrored)
            tail_items = []
            while True:
                try:
                    tail_items.append(tevents.get_nowait())
                except queue.Empty:
                    break
            self.assertFalse(any(it[1] == "log" and "first line" in it[2] for it in tail_items))
            self.assertTrue(any(it[1] == "log" and "[kyty-pipeline-compile]" in it[2] for it in tail_items))
            self.assertTrue(any(it[1] == "log" and "saved 3.5 MB" in it[2] for it in tail_items))

    def test_dashboard_lifecycle_and_chart_guards(self):
        class FakeVar:
            def __init__(self, value=""):
                self._value = value
            def get(self):
                return self._value
            def set(self, value):
                self._value = value

        class FakeWidget:
            def __init__(self, *_args, **_kwargs):
                self.master = _args[0] if _args else None
                self.options = dict(_kwargs)
                self.destroyed = False
                self.lines = []
                self.texts = []
            def grid(self, *_a, **_kw):
                return None
            def pack(self, *_a, **_kw):
                return None
            def bind(self, *_a, **_kw):
                return None
            def columnconfigure(self, *_a, **_kw):
                return None
            def rowconfigure(self, *_a, **_kw):
                return None
            def config(self, **kw):
                self.options.update(kw)
            def configure(self, **kw):
                self.options.update(kw)
            def cget(self, key):
                return self.options.get(key, "")
            def delete(self, *_a):
                self.lines.clear()
                self.texts.clear()
            def create_rectangle(self, *_a, **_kw):
                return None
            def create_line(self, *args, **kw):
                self.lines.append((args, kw))
            def create_text(self, *args, **kw):
                self.texts.append((args, kw))
            def winfo_width(self):
                return 320
            def winfo_height(self):
                return 160
            def title(self, *_a):
                return None
            def geometry(self, *_a):
                return None
            def minsize(self, *_a):
                return None
            def protocol(self, *_a):
                return None
            def after(self, *_a):
                return None
            def destroy(self):
                self.destroyed = True

        class FakeTk:
            StringVar = FakeVar
            BooleanVar = FakeVar
            Frame = FakeWidget
            Label = FakeWidget
            Canvas = FakeWidget
            Checkbutton = FakeWidget

        class FakeTtk:
            Entry = FakeWidget
            Button = FakeWidget
            Spinbox = FakeWidget
            Combobox = FakeWidget

        def make_sample(sec, comp, total_c, queued=0):
            return {
                "seconds": sec,
                "scanning": False,
                "running": 1 if queued else 0,
                "workers": 4,
                "queued": queued,
                "compute": [comp, total_c],
                "graphics": [0, 0],
                "pipelines": [0, 0],
                "ram_free": 1,
                "ram_total": 2,
                "process_ram": 1,
                "system_cpu": 10,
                "system_cores": 8,
                "process_cpu": 5,
                "memory_paused": False,
                "failures": 0,
            }

        import argparse
        import collections

        root = FakeWidget()
        args = argparse.Namespace(
            binary=Path("/tmp/kyty_precache"),
            work=None,
            workers=4,
            jobs=4,
            limit=600,
            mode="Full (All)",
            compute_binaries=True,
            watch_log=None,
            label="",
            log=None,
            start=False,
        )
        base_cli = "gpu = commands.add_parser('driver')\ngpu.add_argument('--jobs')\n"
        with mock.patch.object(self.gui, "_ensure_tk", lambda: None), \
                mock.patch.object(self.gui, "tk", FakeTk), \
                mock.patch.object(self.gui, "ttk", FakeTtk), \
                mock.patch.object(self.gui, "read_precache_cli_text", lambda: base_cli):
            dash = self.gui.Dashboard(root, args)

        self.assertTrue(dash._binaries_compatible())
        self.assertTrue(dash.compute_binaries.get())
        self.assertEqual(dash.binaries_check.cget("state"), "normal")

        dash.mode.set("Graphics only")
        dash.set_controls()
        self.assertFalse(dash._binaries_compatible())
        self.assertFalse(dash.compute_binaries.get())
        self.assertEqual(dash.binaries_check.cget("state"), "disabled")

        with tempfile.TemporaryDirectory() as tmp:
            stop_file = Path(tmp) / "stop"
            dash.stop_directory = None
            dash.stop_signal = stop_file
            dash.active = True
            dash.close()
            self.assertTrue(dash.closing)
            self.assertTrue(stop_file.exists())
            self.assertEqual(dash.phase.cget("text"), "Stopping and saving the cache")
            self.assertEqual(dash.stop_button.cget("state"), "disabled")
            self.assertFalse(root.destroyed)

            replay_samples = [make_sample(sec, min(10, sec // 10), 10, queued=1) for sec in range(0, 80, 10)]
            dash.events.put((
                dash.run_id,
                "replay",
                (
                    replay_samples,
                    [
                        "[kyty-pipeline-compile] kind=compute 0x10 ms=20.0",
                        "Vulkan pipeline cache: saved 4.0 MB",
                    ],
                ),
            ))
            dash.poll()
            self.assertEqual(dash.batches[0], "Cache saved · 4.0 MB")
            self.assertIn("Cache saved · 4.0 MB", dash.batch_text.cget("text"))
            self.assertTrue(dash.milestones)

            dash.events.put((dash.run_id, "sample", make_sample(82, 10, 10, queued=1)))
            dash.events.put((dash.run_id, "log", "[kyty-pipeline-compile] kind=graphics vs=a ps=b ms=33.0"))
            dash.poll()
            self.assertIn("vs=a ps=b (33 ms)", dash.current_shader.cget("text"))

            dash.events.put((dash.run_id, "truncated", None))
            dash.events.put((dash.run_id, "watch_done", "Shader preparation finished"))
            dash.events.put((dash.run_id, "exit", 0))
            dash.poll()
            self.assertEqual(len(dash.samples), 0)
            self.assertEqual(len(dash.queued_samples), 0)
            self.assertEqual(dash.peak_queued, 0)
            self.assertIsNone(dash.sample)
            self.assertEqual(len(dash.milestones), 0)
            self.assertEqual(len(dash.batches), 0)
            self.assertEqual(dash.event_text.cget("text"), "")
            self.assertEqual(dash.batch_text.cget("text"), "")
            self.assertEqual(dash.current_shader.cget("text"), "Last compiled: -")
            self.assertEqual(dash.percent.cget("text"), "100%")
            self.assertTrue(root.destroyed)

            dash.closing = False
            root.destroyed = False
            dash.stop_signal = Path(tmp) / "missing-stop"
            dash.events.put((dash.run_id, "log", "kyty_precache: draining and saving"))
            dash.poll()
            self.assertEqual(dash.phase.cget("text"), "Saving the Vulkan cache")

        dash.samples = collections.deque([
            (10, 1, 0, 0, 0),
            (10, 2, 0, 0, 0),
            (5, 3, 0, 0, 0),
            (20, 4, 0, 0, 0),
        ])
        dash.draw_chart()
        self.assertGreaterEqual(len(dash.chart.lines), 5)

    def test_update_sample_queue_guards_and_final_delta(self):
        class FakeWidget:
            def __init__(self):
                self.text = ""
            def config(self, **kw):
                if "text" in kw:
                    self.text = kw["text"]

        dash = self.gui.Dashboard.__new__(self.gui.Dashboard)
        dash.samples = __import__("collections").deque()
        dash.batches = __import__("collections").deque(maxlen=6)
        dash.milestones = {}
        dash.sample = None
        dash.peak_queued = 0
        dash.queued_samples = __import__("collections").deque()
        dash.stop_directory = None
        dash.stop_signal = Path("/nonexistent")
        dash.watching = False
        dash.percent = FakeWidget()
        dash.total = object()
        dash.phase = FakeWidget()
        dash.timing = FakeWidget()
        dash.category = {name: (FakeWidget(), object(), FakeWidget()) for name in self.gui.SERIES}
        dash.event_text = FakeWidget()
        dash.batch_text = FakeWidget()
        dash.activity = FakeWidget()
        dash.ram = FakeWidget()
        dash.ram_bar = object()
        dash.cpu = FakeWidget()
        dash.cpu_bar = object()
        dash.memory = FakeWidget()
        dash.paint_bar = lambda *_a, **_kw: None
        dash.draw_chart = lambda: None

        def mk(sec, comp, total_c, queued, scanning=False):
            return {
                "seconds": sec,
                "scanning": scanning,
                "running": 1 if queued else 0,
                "workers": 4,
                "queued": queued,
                "compute": [comp, total_c],
                "graphics": [0, 0],
                "pipelines": [0, 0],
                "ram_free": 1,
                "ram_total": 2,
                "process_ram": 1,
                "system_cpu": 10,
                "system_cores": 8,
                "process_cpu": 5,
                "memory_paused": False,
                "failures": 0,
            }

        dash.update_sample(mk(0, 0, 0, 5), redraw=False)
        self.assertEqual(dash.peak_queued, 0)
        dash.update_sample(mk(10, 10, 10, 4), redraw=False)
        self.assertEqual(dash.peak_queued, 4)
        dash.update_sample(mk(15, 10, 20, 4, scanning=True), redraw=False)
        self.assertEqual(dash.peak_queued, 0)
        dash.update_sample(mk(20, 20, 20, 4), redraw=False)
        dash.update_sample(mk(30, 20, 20, 0), redraw=False)
        self.assertTrue(any("+4 queued items" in b for b in dash.batches))
        self.assertEqual(dash.percent.text, "99%")

    def test_cycle2_gui_hardening_guards(self):
        lines, rem, skip = self.gui._append_chunk_lines(b"", False, b"x" * (self.gui.MAX_PARTIAL_BYTES + 10))
        self.assertEqual(lines, [])
        self.assertEqual(rem, b"")
        self.assertTrue(skip)
        lines, rem, skip = self.gui._append_chunk_lines(rem, skip, b"tail\nok\npart")
        self.assertEqual(lines, [b"ok"])
        self.assertEqual(rem, b"part")
        self.assertFalse(skip)

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "_PipelineCache").mkdir()
            (work / "_PipelineCache" / "PPSA00001_01.000.000.kpm").write_bytes(b"")
            (work / "_PipelineCache" / "PPSA00001_01.000.000.code").write_bytes(b"")
            binary = work / "kyty_precache"
            binary.write_bytes(b"")
            events = queue.SimpleQueue()
            self.gui.cook(
                events,
                (binary, work, "PPSA00001", "01.000.000", 4, 4, 60, work / "driver.log", "Compute only", False),
                work / "stop",
                run_id=1,
            )
            kind = events.get_nowait()
            self.assertEqual(kind[1], "error")
            self.assertIn("driver.log", kind[2])

        class FailingWriter:
            def write(self, _text):
                raise OSError("disk full")
            def flush(self):
                raise OSError("disk full")

        with tempfile.TemporaryDirectory() as tmp:
            dlog = Path(tmp) / "driver.log"
            dlog.write_text("[kyty-pipeline-compile] kind=compute 0x1 ms=5.0\n", encoding="utf-8")
            tevents = queue.SimpleQueue()
            tstop = threading.Event()
            tstop.set()
            self.gui._tail_driver_log(dlog, 0, tstop, tevents, FailingWriter(), threading.Lock(), run_id=9)
            self.assertEqual(tevents.get_nowait()[1], "log")

        fake_proc = mock.Mock()
        fake_proc.poll.return_value = None
        holder = {"proc": fake_proc, "lock": threading.Lock()}
        with mock.patch.object(self.gui.os, "name", "posix"):
            self.assertTrue(self.gui._signal_proc_stop(holder))
            fake_proc.send_signal.assert_called_once_with(self.gui.signal.SIGINT)

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "driver.log"
            log.write_text("kyty_precache: GPU first\n", encoding="utf-8")
            events = queue.SimpleQueue()
            stop_flag = threading.Event()
            st_a = os.stat_result((0o100644, 100, 1, 1, 0, 0, 200, 0, 0, 0))
            st_b = os.stat_result((0o100644, 200, 1, 1, 0, 0, 500, 0, 0, 0))
            orig_fstat = os.fstat
            orig_stat = Path.stat
            stat_calls = [0]

            def fake_fstat(fd):
                res = orig_fstat(fd)
                return st_a if res.st_size >= 0 else res

            def fake_stat(self_path, *args, **kwargs):
                if self_path == log:
                    stat_calls[0] += 1
                    return st_b if stat_calls[0] >= 2 else st_a
                return orig_stat(self_path, *args, **kwargs)

            with mock.patch.object(os, "fstat", fake_fstat), mock.patch.object(Path, "stat", fake_stat):
                thread = threading.Thread(target=self.gui.watch_log_file, args=(events, log, stop_flag, 11), daemon=True)
                thread.start()
                seen_kinds = []
                try:
                    deadline = __import__("time").monotonic() + 3.0
                    while "truncated" not in seen_kinds and __import__("time").monotonic() < deadline:
                        try:
                            seen_kinds.append(events.get(timeout=0.5)[1])
                        except queue.Empty:
                            pass
                finally:
                    stop_flag.set()
                    thread.join(timeout=3)
            self.assertIn("truncated", seen_kinds)

        class FakeWidget:
            def __init__(self, text=""):
                self.options = {"text": text}
            def config(self, **kw):
                self.options.update(kw)
            def cget(self, key):
                return self.options.get(key, "")

        dash = self.gui.Dashboard.__new__(self.gui.Dashboard)
        dash.samples = __import__("collections").deque()
        dash.batches = __import__("collections").deque(maxlen=6)
        dash.milestones = {}
        dash.sample = None
        dash.peak_queued = 0
        dash.queued_samples = __import__("collections").deque()
        dash.stop_directory = None
        dash.stop_signal = Path("/nonexistent")
        dash.watching = True
        dash.active = False
        dash.closing = False
        dash.run_id = 1
        dash.events = queue.SimpleQueue()
        dash.percent = FakeWidget()
        dash.total = object()
        dash.phase = FakeWidget()
        dash.timing = FakeWidget()
        dash.category = {name: (FakeWidget(), object(), FakeWidget()) for name in self.gui.SERIES}
        dash.event_text = FakeWidget()
        dash.batch_text = FakeWidget()
        dash.activity = FakeWidget()
        dash.ram = FakeWidget()
        dash.ram_bar = object()
        dash.cpu = FakeWidget()
        dash.cpu_bar = object()
        dash.memory = FakeWidget()
        dash.current_shader = FakeWidget()
        dash.start_button = FakeWidget()
        dash.path_entry = FakeWidget()
        dash.browse_button = FakeWidget()
        dash.spinners = []
        dash.binaries_check = FakeWidget()
        dash.mode_combo = FakeWidget()
        dash.stop_button = FakeWidget()
        dash.binaries_supported = True
        dash._user_compute_binaries = False
        dash.mode = mock.Mock(get=lambda: "Ready-to-Play")
        dash.compute_binaries = mock.Mock()
        dash.paint_bar = lambda *_a, **_kw: None
        dash.draw_chart = mock.Mock()
        dash.app = mock.Mock()

        dash.set_controls()
        dash.compute_binaries.set.assert_called_with(True)
        dash.mode = mock.Mock(get=lambda: "Full (All)")
        dash.set_controls()
        dash.compute_binaries.set.assert_called_with(False)

        dash.update_sample({
            "seconds": 20, "scanning": False, "running": 0, "workers": 4, "queued": 0,
            "compute": [5, 10], "graphics": [0, 0], "pipelines": [0, 0],
            "ram_free": 1, "ram_total": 2, "process_ram": 1,
            "system_cpu": 10, "system_cores": 8, "process_cpu": 5,
            "memory_paused": False, "failures": 0,
        }, redraw=False, refresh=False)
        dash.update_sample({
            "seconds": 10, "scanning": False, "running": 0, "workers": 4, "queued": 0,
            "compute": [6, 10], "graphics": [0, 0], "pipelines": [0, 0],
            "ram_free": 1, "ram_total": 2, "process_ram": 1,
            "system_cpu": 10, "system_cores": 8, "process_cpu": 5,
            "memory_paused": False, "failures": 0,
        }, redraw=False, refresh=True)
        self.assertIn("0/min", dash.category["compute"][2].cget("text"))

        dash.events.put((1, "watch_done", "Shader preparation finished"))
        dash.poll()
        self.assertEqual(dash.percent.cget("text"), "100%")

        with mock.patch.object(self.gui, "read_precache_cli_text", lambda: "gpu = commands.add_parser('driver')\ngpu.add_argument('--title')\ngpu.add_argument('--version')\ngpu.add_argument('--workers')\ngpu.add_argument('--driver-jobs')\ngpu.add_argument('--budget')\ngpu.add_argument('--compute-binaries')\n"), \
                mock.patch.object(self.gui, "_ensure_tk", lambda: None), \
                mock.patch.object(self.gui, "tk", mock.Mock()), \
                mock.patch.object(self.gui, "Dashboard", return_value=mock.Mock()) as dash_cls, \
                mock.patch.object(self.gui.sys, "argv", ["precook_gui.py"]):
            self.gui.main()
            parsed = dash_cls.call_args[0][1]
            self.assertFalse(parsed.compute_binaries)

        for path in (GUI_PATH, Path(__file__)):
            self.assertNotIn("\u2014", path.read_text(encoding="utf-8"))

    def test_cycle3_tail_stop_and_poll_resilience(self):
        with tempfile.TemporaryDirectory() as tmp:
            dlog = Path(tmp) / "driver.log"
            out_path = Path(tmp) / "out.log"
            lines = [f"[kyty-pipeline-compile] kind=compute {i:04d} ms=1.0 payload={'x' * 50}\n" for i in range(1100)]
            lines.append("[kyty-pipeline-compile] kind=compute tail ms=2.0")
            payload = "".join(lines)
            self.assertGreater(len(payload.encode("utf-8")), self.gui.READ_CHUNK_BYTES)
            dlog.write_text(payload, encoding="utf-8")
            tevents = queue.SimpleQueue()
            tstop = threading.Event()
            tstop.set()
            with out_path.open("w", encoding="utf-8") as out:
                self.gui._tail_driver_log(dlog, 0, tstop, tevents, out, threading.Lock(), run_id=7)
            mirrored = out_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(mirrored), 1101)
            self.assertIn("0000 ms=1.0", mirrored[0])
            self.assertIn("1099 ms=1.0", mirrored[1099])
            self.assertEqual(mirrored[1100], "[kyty-pipeline-compile] kind=compute tail ms=2.0")

        holder = {"proc": None, "stop_requested": False, "signaled": False, "lock": threading.Lock()}
        fake_proc = mock.Mock()
        fake_proc.poll.return_value = None
        with mock.patch.object(self.gui.os, "name", "posix"):
            self.assertFalse(self.gui._signal_proc_stop(holder))
            self.assertTrue(holder["stop_requested"])
            self.gui._set_proc_handle(holder, fake_proc)
            fake_proc.send_signal.assert_called_once_with(self.gui.signal.SIGINT)
            self.assertFalse(self.gui._signal_proc_stop(holder))
            fake_proc.send_signal.assert_called_once_with(self.gui.signal.SIGINT)
            self.gui._set_proc_handle(holder, None)
            self.assertFalse(holder["signaled"])
            self.gui._reset_proc_holder(holder)
            self.assertFalse(holder["stop_requested"])

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "_PipelineCache").mkdir()
            binary = work / "kyty_precache"
            binary.write_bytes(b"")
            stop_file = work / "stop"
            events = queue.SimpleQueue()
            holder = {"proc": None, "stop_requested": True, "signaled": False, "lock": threading.Lock()}
            with mock.patch.object(self.gui.subprocess, "Popen") as popen_mock:
                self.gui.cook(
                    events,
                    (binary, work, "PPSA00001", "01.000.000", 4, 4, 60, work / "full.log", "Full (All)", False),
                    stop_file,
                    run_id=1,
                    proc_holder=holder,
                )
                popen_mock.assert_not_called()
            self.assertEqual(events.get_nowait(), (1, "exit", 130))
            self.assertIn("precook-exit 130", (work / "full.log").read_text(encoding="utf-8"))

            events = queue.SimpleQueue()
            with mock.patch.object(self.gui.subprocess, "Popen") as popen_mock:
                self.gui.cook(
                    events,
                    (binary, work, "PPSA00001", "01.000.000", 4, 4, 60, work / "cli.log", "Compute only", False),
                    stop_file,
                    run_id=2,
                    proc_holder=holder,
                )
                popen_mock.assert_not_called()
            self.assertEqual(events.get_nowait(), (2, "exit", 130))
            self.assertIn("precook-exit 130", (work / "cli.log").read_text(encoding="utf-8"))

            events = queue.SimpleQueue()
            holder_ok = {"proc": None, "stop_requested": False, "signaled": False, "lock": threading.Lock()}
            with mock.patch.object(self.gui.subprocess, "Popen", side_effect=self.gui.subprocess.SubprocessError("boom")):
                self.gui.cook(
                    events,
                    (binary, work, "PPSA00001", "01.000.000", 4, 4, 60, work / "err.log", "Full (All)", False),
                    work / "no-stop",
                    run_id=3,
                    proc_holder=holder_ok,
                )
            ev = events.get_nowait()
            self.assertEqual(ev[1], "error")
            self.assertIn("boom", ev[2])

        class FakeWidget:
            def __init__(self, text=""):
                self.options = {"text": text}
            def config(self, **kw):
                self.options.update(kw)
            def cget(self, key):
                return self.options.get(key, "")

        dash = self.gui.Dashboard.__new__(self.gui.Dashboard)
        dash.samples = __import__("collections").deque()
        dash.batches = __import__("collections").deque(maxlen=6)
        dash.milestones = {}
        dash.sample = None
        dash.peak_queued = 0
        dash.queued_samples = __import__("collections").deque()
        dash.watching = False
        dash.active = True
        dash.closing = False
        dash.run_id = 4
        dash.events = queue.SimpleQueue()
        dash.phase = FakeWidget()
        dash.percent = FakeWidget()
        dash.total = object()
        dash.stop_button = FakeWidget()
        dash.current_shader = FakeWidget()
        dash.batch_text = FakeWidget()
        dash.event_text = FakeWidget()
        dash.start_button = FakeWidget()
        dash.path_entry = FakeWidget()
        dash.browse_button = FakeWidget()
        dash.spinners = []
        dash.binaries_check = FakeWidget()
        dash.mode_combo = FakeWidget()
        dash.binaries_supported = True
        dash._user_compute_binaries = False
        dash.mode = mock.Mock(get=lambda: "Full (All)")
        dash.compute_binaries = mock.Mock()
        dash.paint_bar = lambda *_a, **_kw: None
        dash.draw_chart = mock.Mock()
        dash.app = mock.Mock()

        fake_proc2 = mock.Mock()
        fake_proc2.poll.return_value = None
        dash.proc_holder = {"proc": fake_proc2, "stop_requested": False, "signaled": False, "lock": threading.Lock()}
        bad_stop = mock.Mock()
        bad_stop.exists.return_value = False
        bad_stop.touch.side_effect = OSError("readonly fs")
        dash.stop_signal = bad_stop
        with mock.patch.object(self.gui.os, "name", "posix"):
            dash.stop()
            dash.close()
        fake_proc2.send_signal.assert_called_once_with(self.gui.signal.SIGINT)
        self.assertEqual(dash.stop_button.cget("state"), "disabled")

        bad_cleanup = mock.Mock()
        bad_cleanup.cleanup.side_effect = OSError("busy handle")
        dash.stop_directory = bad_cleanup
        dash.closing = False
        dash.events.put((4, "sample", {"seconds": 1}))
        dash.events.put((4, "sample", ["not", "a", "dict"]))
        dash.events.put((4, "replay", ([{"seconds": 2}, "bad"], [])))
        dash.events.put((4, "exit", 0))
        dash.poll()
        bad_cleanup.cleanup.assert_called_once()
        self.assertIsNone(dash.stop_directory)
        self.assertFalse(dash.active)
        dash.app.after.assert_called_with(160, dash.poll)

        with tempfile.TemporaryDirectory() as tmp:
            dlog = Path(tmp) / "driver.log"
            dlog.write_bytes(b"line1\n")
            out_path = Path(tmp) / "out.log"
            st_a = os.stat_result((0o100644, 10, 1, 1, 0, 0, 6, 0, 0, 0))
            st_b = os.stat_result((0o100644, 20, 1, 1, 0, 0, 6, 0, 0, 0))
            st_c = os.stat_result((0o100644, 30, 1, 1, 0, 0, 6, 0, 0, 0))
            orig_stat = Path.stat
            fstat_seq = iter([st_a, st_c])
            stat_seq = iter([st_a, st_a, st_b, st_b, st_c, st_c])

            def fake_stat(self_path, *args, **kwargs):
                if self_path == dlog:
                    return next(stat_seq, st_c)
                return orig_stat(self_path, *args, **kwargs)

            def fake_fstat(_fd):
                return next(fstat_seq, st_c)

            tstop = threading.Event()
            seen_wait = [0]

            def stop_after_two(_timeout):
                seen_wait[0] += 1
                if seen_wait[0] >= 2:
                    tstop.set()
                return tstop.is_set()

            fstat_calls = []

            def spy_fstat(fd):
                fstat_calls.append(fd)
                return fake_fstat(fd)

            tevents = queue.SimpleQueue()
            with mock.patch.object(Path, "stat", fake_stat), \
                    mock.patch.object(self.gui.os, "fstat", spy_fstat), \
                    mock.patch.object(tstop, "wait", stop_after_two), \
                    out_path.open("w", encoding="utf-8") as out:
                self.gui._tail_driver_log(dlog, 0, tstop, tevents, out, threading.Lock(), run_id=12)
            self.assertEqual(len(fstat_calls), 2)

    def test_watch_replay_and_poll_resilience_on_malformed_and_overflow_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "malformed.log"
            log.write_text(
                "\n".join([
                    "kyty_precache: GPU Test",
                    'precook-progress null',
                    'precook-progress [1, 2, 3]',
                    'precook-progress {"seconds": null, "compute": [1, 2]}',
                    'precook-progress {"seconds": true, "compute": [1, 2]}',
                    'precook-progress {"seconds": 10, "compute": [1, 2], "graphics": [0, 0], '
                    '"pipelines": [0, 0], "scanning": false, "memory_paused": false}',
                    "kyty_precache: done",
                ]) + "\n",
                encoding="utf-8",
            )
            events = queue.SimpleQueue()
            stop = threading.Event()
            self.gui.watch_log_file(events, log, stop, run_id=9)
            seen = []
            while not events.empty():
                seen.append(events.get_nowait())
            replay = [val for _rid, kind, val in seen if kind == "replay"]
            self.assertEqual(len(replay), 1)
            self.assertEqual(len(replay[0][0]), 1)
            self.assertEqual(replay[0][0][0]["seconds"], 10)
            self.assertTrue(any(kind == "watch_done" for _rid, kind, _val in seen))

            err_events = queue.SimpleQueue()
            with mock.patch.object(self.gui, "latest_session_offset", side_effect=RuntimeError("boom")):
                self.gui.watch_log_file(err_events, log, stop, run_id=10)
            err_kind, err_val = err_events.get_nowait()[1:]
            self.assertEqual(err_kind, "error")
            self.assertIn("boom", err_val)

        self.assertEqual(self.gui.duration(float("inf")), "-")
        self.assertEqual(self.gui.duration(float("nan")), "-")
        self.assertEqual(self.gui.duration(True), "-")
        self.assertEqual(self.gui._format_finish(1e20), "-")
        self.assertEqual(self.gui._format_finish(float("inf")), "-")

        class FakeWidget:
            def __init__(self):
                self.opts = {}

            def config(self, **kw):
                self.opts.update(kw)

        dash = self.gui.Dashboard.__new__(self.gui.Dashboard)
        dash.active = False
        dash.watching = True
        dash.closing = False
        dash.run_id = 7
        dash.events = queue.SimpleQueue()
        dash.samples = self.gui.deque()
        dash.queued_samples = self.gui.deque()
        dash.peak_queued = 0
        dash.sample = None
        dash.milestones = {}
        dash.batches = self.gui.deque(maxlen=6)
        dash.phase = FakeWidget()
        dash.percent = FakeWidget()
        dash.timing = FakeWidget()
        dash.activity = FakeWidget()
        dash.ram = FakeWidget()
        dash.cpu = FakeWidget()
        dash.memory = FakeWidget()
        dash.ram_bar = object()
        dash.cpu_bar = object()
        dash.total = object()
        dash.current_shader = FakeWidget()
        dash.batch_text = FakeWidget()
        dash.event_text = FakeWidget()
        dash.category = {name: (FakeWidget(), object(), FakeWidget()) for name in self.gui.SERIES}
        dash.paint_bar = lambda *_a, **_kw: None
        dash.draw_chart = mock.Mock()
        dash.set_controls = mock.Mock()
        dash.app = mock.Mock()
        dash.stop_directory = object()
        dash.stop_signal = mock.Mock()
        dash.stop_signal.exists.side_effect = OSError("network share gone")

        dash.events.put((7, "sample", {
            "seconds": 5, "compute": [], "graphics": [0, 0], "pipelines": [0, 0],
            "scanning": False, "memory_paused": False,
        }))
        dash.events.put((7, "sample", {
            "seconds": 10, "compute": [1, 10**18], "graphics": [0, 0], "pipelines": [0, 0],
            "scanning": False, "memory_paused": False, "running": 1, "workers": 4,
            "ram_free": 4 * self.gui.GIB, "process_ram": self.gui.GIB, "ram_total": 16 * self.gui.GIB,
            "system_cpu": 25.0, "system_cores": 8, "process_cpu": 10.0, "failures": 0,
        }))
        dash.events.put((7, "sample", {
            "seconds": 70, "compute": [2, 10**18], "graphics": [0, 0], "pipelines": [0, 0],
            "scanning": False, "memory_paused": False, "running": 1, "workers": 4,
            "ram_free": 4 * self.gui.GIB, "process_ram": self.gui.GIB, "ram_total": 16 * self.gui.GIB,
            "system_cpu": 25.0, "system_cores": 8, "process_cpu": 10.0, "failures": 0,
        }))
        dash.events.put((7, "log", "kyty_precache: draining and saving"))
        dash.poll()
        self.assertEqual(len(dash.samples), 2)
        self.assertIn("Finish  -", dash.timing.opts["text"])
        self.assertEqual(dash.phase.opts["text"], "Saving the Vulkan cache")
        dash.app.after.assert_called_once_with(160, dash.poll)


if __name__ == "__main__":
    unittest.main()
