from pathlib import Path
import contextlib
import io
import os
import stat
import struct
import sys
import tempfile
import unittest

if os.name != "nt":
    import fcntl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "precache"))

if os.name != "nt":
    from startup_gate import main, private_cache, summarize


STAMP = 0x1234ABCD5678EF01
LOADED = "Vulkan pipeline cache: loaded 4295.10 MB from _PipelineCache/T.bin"
RELEASE = "[kyty-startup] manifest_release monotonic_ns=5 result={} elapsed_s={} jobs_finished=9 jobs_total=9"
UNRESOLVED = "[kyty-startup] unresolved modules=0 graphics_dependencies=0 unsupported=0 unreadable=0"
STARTUP = ("Pipeline manifest: startup modules {} built, 900 cached, 0 failed; graphics pipelines {} built, 700 known, "
           "0 failed; compute pipelines 0 built, 500 cached, {} failed")
COMPILE = ("[kyty-pipeline-compile] kind={} cs=0123456789abcdef words=60000 file=- binary=absent cache=miss ms=9.0 "
           "result=Success saved=1")
TRAVERSAL = "[kyty-startup] unresolved_compute shader=1b40c4c36dea3c5d variant=a8d2bece4a8d2ce1 reason=traversal_failed"


def good(release="ready", elapsed="12.5", built=0, graphics=0, failed=0):
    return [LOADED, RELEASE.format(release, elapsed), UNRESOLVED, STARTUP.format(built, graphics, failed)]


@unittest.skipIf(os.name == "nt", "the fake replay tool is a shell script and the lock uses flock")
class StartupGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.lock = self.root / "game.lock"
        self.held = open(self.lock, "a+")
        fcntl.flock(self.held, fcntl.LOCK_SH)

    def tearDown(self):
        self.held.close()
        self.temp.cleanup()

    def source(self, stamp=STAMP):
        if (self.root / "cache").exists():
            return self.root / "cache", self.root / "nvcache.sh"
        shared = self.root / "shared"
        binaries = self.root / "binaries"
        cache = self.root / "cache"
        for path in (shared, binaries, cache):
            path.mkdir(exist_ok=True)
        (shared / "T_1.shared.kpm").write_text("manifest")
        (binaries / "a-b.bin").write_bytes(b"binary")
        (cache / "T.bin").write_bytes(b"driver")
        (cache / "T.shaders").write_bytes(struct.pack("<Q", stamp) + b"store")
        os.symlink(shared / "T_1.shared.kpm", cache / "T_1.shared.kpm")
        os.symlink(binaries, cache / "T_1.compute-v1")
        nvcache = self.root / "nvcache"
        (nvcache / "GLCache").mkdir(parents=True)
        (nvcache / "GLCache" / "T0.toc").write_bytes(b"toc")
        script = self.root / "nvcache.sh"
        script.write_text(f"unset DISPLAY\nexport __GL_SHADER_DISK_CACHE=1\nexport __GL_SHADER_DISK_CACHE_PATH={nvcache}\n"
                          "export __GL_SHADER_DISK_CACHE_APP_NAME=App\nexport __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1\n")
        return cache, script

    def tool(self, lines, code=0, stamp=STAMP, sleep=0):
        tool = self.root / "tool"
        tool.mkdir(exist_ok=True)
        (tool / "kytyShaderStoreStamp.h").write_text(
            f"#ifndef KYTY_SHADER_STORE_STAMP\n#define KYTY_SHADER_STORE_STAMP 0x{stamp:016x}ULL\n#endif\n")
        script = tool / "kyty_precache"
        body = "".join(f"echo '{line}'\n" for line in lines)
        script.write_text("#!/bin/sh\n"
                          "test -d \"$1/_PipelineCache/T_1.compute-v1\" && test \"$2 $3\" = \"T 1\" || exit 9\n"
                          f"env > \"$1/env.txt\"\nsleep {sleep}\n{body}exit {code}\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        return tool

    def run_gate(self, tool, cache, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["--tool", str(tool), "--cache", str(cache), "--work",
                         str(self.root / "work"), "--lock", str(self.lock), "--min-found", "1000", *extra])
        return code, out.getvalue()

    def gate(self, lines, *extra, code=0, sleep=0):
        cache, _ = self.source()
        return self.run_gate(self.tool(lines, code=code, sleep=sleep), cache, *extra)

    def test_private_copy_leaves_the_source_alone(self):
        cache, _ = self.source()
        target = self.root / "copy"
        self.assertEqual(private_cache(cache, target), 1)
        compute = target / "T_1.compute-v1"
        self.assertTrue(compute.is_dir() and not compute.is_symlink())
        self.assertEqual(os.stat(compute / "a-b.bin").st_ino, os.stat(self.root / "binaries" / "a-b.bin").st_ino)
        self.assertEqual(os.stat(target / "T.bin").st_ino, os.stat(cache / "T.bin").st_ino)
        self.assertNotEqual(os.stat(target / "T.shaders").st_ino, os.stat(cache / "T.shaders").st_ino)
        self.assertTrue((target / "T_1.shared.kpm").is_symlink())
        (compute / "new.bin").write_bytes(b"new")
        self.assertFalse((self.root / "binaries" / "new.bin").exists())

    def test_summary_counts_compilations_and_refusals(self):
        log = self.root / "log.txt"
        log.write_text("\n".join([LOADED, COMPILE.format("compute"), COMPILE.format("graphics"), COMPILE.format("compute"),
                                  "[kyty-pipeline-binary] refused kind=compute", TRAVERSAL, *good()[1:]]) + "\n")
        summary = summarize(log)
        self.assertEqual(summary["compiles"], {"compute": 2, "graphics": 1})
        self.assertEqual(summary["refused"], 1)
        self.assertEqual(summary["loaded_mb"], 4295.10)
        self.assertEqual((summary["release"], summary["elapsed"]), ("ready", 12.5))
        self.assertEqual(summary["unresolved_reasons"], {("compute", "traversal_failed"): 1})
        self.assertEqual(summary["startup"], (0, 900, 0, 0, 700, 0, 0, 500, 0))

    def test_passes_without_compilations_or_driver_disk_cache(self):
        code, out = self.gate(good())
        self.assertEqual(code, 0, out)
        self.assertIn("startup gate: PASS", out)
        self.assertIn("store stamp 0x1234abcd5678ef01, tool stamp 0x1234abcd5678ef01", out)
        env = dict(line.split("=", 1) for line in (self.root / "work" / "env.txt").read_text().splitlines() if "=" in line)
        self.assertEqual(env["__GL_SHADER_DISK_CACHE"], "0")
        self.assertNotIn("__GL_SHADER_DISK_CACHE_PATH", env)
        self.assertNotIn("DISPLAY", env)
        self.assertFalse((self.root / "work" / "nvcache").exists())

    def test_fails_on_a_compilation(self):
        code, out = self.gate([COMPILE.format("graphics"), *good()])
        self.assertEqual(code, 1)
        self.assertIn("1 driver compilations (graphics 1)", out)

    def test_fails_on_a_refused_binary_alone(self):
        code, out = self.gate(["[kyty-pipeline-binary] refused kind=compute", *good()])
        self.assertEqual(code, 1)
        self.assertIn("1 pipeline binaries refused", out)

    def test_fails_on_a_tool_failure_alone(self):
        code, out = self.gate(good(), code=3)
        self.assertEqual(code, 1)
        self.assertIn("exit 3", out)

    def test_fails_on_a_partial_release(self):
        code, out = self.gate(good(release="partial"))
        self.assertEqual(code, 1)
        self.assertIn("manifest released partial", out)

    def test_tolerated_reason_allows_a_partial_release(self):
        lines = [TRAVERSAL, *good(release="partial", failed=1)]
        code, out = self.gate(lines)
        self.assertEqual(code, 1)
        self.assertIn("unresolved compute traversal_failed 1", out)
        os.rename(self.root / "work", self.root / "first")
        code, out = self.gate(lines, "--tolerate", "traversal_failed")
        self.assertEqual(code, 0, out)

    def test_fails_on_a_slow_release_or_startup_work(self):
        code, out = self.gate(good(elapsed="75.0", built=2, graphics=1))
        self.assertEqual(code, 1)
        self.assertIn("release after 75.0 s", out)
        self.assertIn("startup built 2 modules, 1 graphics and 0 compute pipelines", out)

    def test_fails_when_too_few_pipelines_are_found(self):
        code, out = self.gate(good(), "--min-found", "5000")
        self.assertEqual(code, 1)
        self.assertIn("only 1200 pipelines found (minimum 5000)", out)

    def test_fails_without_a_loaded_cache(self):
        code, out = self.gate(["Vulkan pipeline cache: invalidating x (invalid file size)", *good()[1:]])
        self.assertEqual(code, 1)
        self.assertIn("driver cache not loaded", out)

    def test_fails_on_timeout(self):
        code, out = self.gate(good(), "--timeout", "1", sleep=5)
        self.assertEqual(code, 1)
        self.assertIn("timed out", out)

    def test_refuses_another_stamp(self):
        cache, script = self.source(stamp=STAMP + 1)
        code, out = self.run_gate(self.tool(good()), cache, "--game-env", str(script))
        self.assertEqual(code, 1)
        self.assertIn("the tool was not built for this store", out)
        self.assertFalse((self.root / "work").exists())

    def test_refuses_without_the_shared_game_lock(self):
        self.held.close()
        code, out = self.gate(good())
        self.assertEqual(code, 1)
        self.assertIn("the game lock is free", out)
        self.held = open(self.lock, "a+")
        fcntl.flock(self.held, fcntl.LOCK_EX)
        code, out = self.gate(good())
        self.assertEqual(code, 1)
        self.assertIn("the game lock is exclusive", out)

    def test_store_stamp_prefers_base_on_equal_mtime_ns(self):
        from startup_gate import store_stamp
        cache = self.root / "tie_cache"
        cache.mkdir()
        base = cache / "T.shaders"
        hashed = cache / "T.00000000000000ab.shaders"
        base.write_bytes(struct.pack("<Q", STAMP) + b"base")
        hashed.write_bytes(struct.pack("<Q", STAMP + 1) + b"hash")
        os.utime(base, ns=(1_700_000_000_123_456_789, 1_700_000_000_123_456_789))
        os.utime(hashed, ns=(1_700_000_000_123_456_789, 1_700_000_000_123_456_789))
        self.assertEqual(store_stamp(cache, "T"), f"0x{STAMP:016x}")


if __name__ == "__main__":
    unittest.main()
