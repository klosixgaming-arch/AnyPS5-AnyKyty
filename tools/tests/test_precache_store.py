from pathlib import Path
import argparse
import contextlib
import ctypes
import ctypes.util
import errno
import gc
import io
import os
import shlex
import struct
import sys
import tempfile
import unittest
import unittest.mock
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "precache"))

import cache_store

STEM = "TITLE0001_01.00"
TITLE = "TITLE0001"
STAMP = "0x1234abcd5678ef01"
SIGNATURE = b"KytyPC2:10de2704:00000000:00000001:" + b"a" * 32 + b"\n"


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cache_store.main([str(part) for part in argv])
        except SystemExit as exit_:
            code = exit_.code
    return code, out.getvalue(), err.getvalue()


def code_store(path, hashes):
    with open(path, "wb") as out:
        out.write(struct.pack("<Q", cache_store.MAGIC))
        for hash_ in hashes:
            payload = bytes(range(16))
            out.write(struct.pack("<QII", hash_, 4, len(payload)) + payload)


def manifest(path, modules, pipelines, tail=""):
    with open(path, "w", encoding="utf-8") as out:
        out.write(cache_store.HEADER + "\n")
        for line in modules + pipelines:
            out.write(line + "\n")
        out.write(tail)


def module(identity, code):
    return f"M {identity:012x} cs code={code:016x}"


def compute_key(value):
    return struct.pack("<I", 32) + bytes([value]) * 32


def compute_index(entries, magic=b"KYTYCB2\0"):
    header = magic + compute_key(1) + compute_key(2) + struct.pack("<I", len(entries))
    return header + b"".join(compute_key(3) + struct.pack("<IQ", size, checksum) for size, checksum in entries)


def pipeline(*identities):
    return "P " + " ".join(f"{name}={identity:012x}" for name, identity in zip("vhdp", identities))


def libraries_available():
    try:
        cache_store.xxh3()
        cache_store.zstd_decompress()
    except OSError:
        return False
    return True


def symlinks_allowed():
    with tempfile.TemporaryDirectory() as folder:
        try:
            os.symlink(folder, os.path.join(folder, "link"))
        except OSError:
            return False
    return True


def folder_link(target, link):
    if os.name == "nt":
        cache_store._winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target)


def compress(raw):
    if os.name == "nt":
        with contextlib.suppress(ImportError):
            from compression import zstd
            return zstd.compress(raw, 1)
    lib = ctypes.CDLL(ctypes.util.find_library("zstd") or "libzstd.so.1")
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    out = ctypes.create_string_buffer(lib.ZSTD_compressBound(len(raw)))
    size = lib.ZSTD_compress(out, len(out), raw, len(raw), 1)
    return ctypes.string_at(out, size)


def frame(raw):
    payload = compress(raw)
    return struct.pack("<IIQ", len(payload), len(raw), cache_store.xxh3()(payload, len(payload))) + payload


def module_record(hash_, identity):
    return (bytes([cache_store.STORE_RECORD_MODULE]) + struct.pack("<I", 0) + struct.pack("<Q", hash_)
            + struct.pack("<I", 0) + struct.pack("<I", 0) + struct.pack("<I", 4) + b"spir"
            + struct.pack("<Q", identity))


def pipeline_record(*identities):
    return bytes([cache_store.STORE_RECORD_PIPELINE]) + struct.pack("<4Q", *identities)


def shader_store(path, stamp, records):
    with open(path, "wb") as out:
        out.write(struct.pack("<Q", int(stamp, 16)) + bytes(18))
        for raw in records:
            out.write(frame(raw))


class StampTest(unittest.TestCase):
    def test_reads_the_generated_header(self):
        with tempfile.TemporaryDirectory() as folder:
            generated = Path(folder) / "core" / "kyty" / "generated"
            generated.mkdir(parents=True)
            (generated / "kytyShaderStoreStamp.h").write_text("#define KYTY_SHADER_STORE_STAMP 0x1234ABCD5678EF01ULL\n")
            self.assertEqual(run("stamp", folder), (0, STAMP + "\n", ""))

    def test_missing_header_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _, _ = run("stamp", folder)
            self.assertIsInstance(code, str)
            self.assertIn("cannot read", code)

    def test_rejects_a_malformed_stamp(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _, _ = run("--root", folder, "binary-dir", "--stamp", "0x12")
            self.assertIn("invalid stamp", code)

    def test_binary_dir_follows_the_rt_profile(self):
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KYTY_NATIVE_RT", None)
            self.assertEqual(run("--root", folder, "binary-dir", "--stamp", STAMP)[1].strip(),
                             os.path.join(os.path.abspath(folder), "by-stamp", STAMP))
            os.environ["KYTY_NATIVE_RT"] = "0"
            self.assertEqual(run("--root", folder, "binary-dir", "--stamp", STAMP)[1].strip(),
                             os.path.join(os.path.abspath(folder), "by-stamp", STAMP, "rt-emulated"))


class SharedStoreTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name) / "store"
        self.session = Path(self.folder.name) / "session" / "_PipelineCache"
        self.session.mkdir(parents=True)
        code_store(self.session / (STEM + ".code"), [0xA1, 0xB2])
        manifest(self.session / (STEM + ".kpm"), [module(1, 0xA1), module(2, 0xB2)], [pipeline(1, 2)])

    def shared(self):
        records = cache_store.read_code(str(self.root / "shared" / (STEM + ".code")))
        modules, pipelines = cache_store.read_kpm(str(self.root / "shared" / (STEM + ".shared.kpm")))
        return set(records), set(modules), pipelines

    def test_merge_collects_a_session_and_is_idempotent(self):
        self.assertEqual(run("--root", self.root, "merge", self.session)[0], 0)
        self.assertEqual(self.shared(), ({0xA1, 0xB2}, {f"{1:012x}", f"{2:012x}"}, [pipeline(1, 2)]))
        before = (self.root / "shared" / (STEM + ".shared.kpm")).read_bytes()
        self.assertEqual(run("--root", self.root, "merge", self.session)[0], 0)
        self.assertEqual((self.root / "shared" / (STEM + ".shared.kpm")).read_bytes(), before)

    def test_merge_adds_a_second_session_without_losing_the_first(self):
        run("--root", self.root, "merge", self.session)
        other = self.session.parent / "other" / "_PipelineCache"
        other.mkdir(parents=True)
        code_store(other / (STEM + ".code"), [0xC3])
        manifest(other / (STEM + ".kpm"), [module(3, 0xC3)], [pipeline(3, 1)])
        run("--root", self.root, "merge", other)
        codes, modules, pipelines = self.shared()
        self.assertEqual(codes, {0xA1, 0xB2, 0xC3})
        self.assertEqual(len(modules), 3)
        self.assertEqual(len(pipelines), 2)

    def test_recover_ignores_a_line_cut_by_a_crash(self):
        manifest(self.session / (STEM + ".kpm"), [module(1, 0xA1)], [pipeline(1, 1)], tail="P v=000000")
        run("--root", self.root, "merge", self.session, "--recover")
        self.assertEqual(self.shared()[2], [pipeline(1, 1)])

    def test_refused_shader_never_enters_the_shared_store(self):
        self.assertEqual(run("--root", self.root, "refuse", "0xB2", "crashes", "the", "driver")[0], 0)
        run("--root", self.root, "merge", self.session)
        codes, modules, pipelines = self.shared()
        self.assertEqual(codes, {0xA1})
        self.assertEqual(modules, {f"{1:012x}"})
        self.assertEqual(pipelines, [])
        self.assertIn("crashes the driver", (self.root / "shared" / "refused.txt").read_text())

    def test_refuse_removes_what_is_already_shared(self):
        run("--root", self.root, "merge", self.session)
        run("--root", self.root, "refuse", "a1")
        self.assertEqual(self.shared()[0], {0xB2})

    def test_refuse_before_any_shared_store_is_remembered(self):
        code, out, _ = run("--root", self.root, "refuse", "dead", "hang")
        self.assertEqual(code, 0)
        self.assertIn("no shared store yet", out)
        run("--root", self.root, "merge", self.session)
        self.assertEqual(self.shared()[0], {0xA1, 0xB2})
        run("--root", self.root, "refuse", "b2")
        self.assertEqual(self.shared()[0], {0xA1})

    def test_refuse_rejects_a_value_that_is_not_a_hash(self):
        code, _, _ = run("--root", self.root, "refuse", "not-a-hash")
        self.assertIn("invalid shader hash", code)

    def test_init_takes_the_stem_from_the_file_names(self):
        code, out, _ = run("--root", self.root, "init", "--code", self.session / (STEM + ".code"),
                           "--kpm", self.session / (STEM + ".kpm"))
        self.assertEqual(code, 0)
        self.assertIn("2 shaders", out)

    def test_init_needs_a_stem_when_the_files_are_not_named_after_the_title(self):
        code_store(self.session / "shaders.code", [0xA1])
        manifest(self.session / "shaders.compute.kpm", [module(1, 0xA1)], [])
        args = ("--root", self.root, "init", "--code", self.session / "shaders.code",
                "--kpm", self.session / "shaders.compute.kpm")
        self.assertIn("--stem", run(*args)[0])
        self.assertEqual(run("--root", self.root, "--stem", STEM, "init", *args[3:])[0], 0)
        self.assertEqual(self.shared()[0], {0xA1})

    def test_a_title_without_a_version_is_its_own_stem(self):
        store = cache_store.Store(self.root, "NOVERSION")
        self.assertEqual(store.title, "NOVERSION")
        self.assertEqual(cache_store.Store(self.root, "A_B_01.00").title, "A_B")
        self.assertEqual(cache_store.Store(self.root, "A_B_01.00", "A").title, "A")

    def test_title_option_selects_the_store_file_names(self):
        (self.session / "A_B_01.00.code").write_bytes((self.session / (STEM + ".code")).read_bytes())
        (self.session / (STEM + ".code")).unlink()
        run("--root", self.root, "--stem", "A_B_01.00", "merge", self.session)
        (self.session / "A.shaders").write_bytes(struct.pack("<Q", int(STAMP, 16)) + bytes(18))
        run("--root", self.root, "--stem", "A_B_01.00", "--title", "A", "checkpoint", self.session, "--stamp", STAMP)
        self.assertTrue((self.root / "by-stamp" / STAMP / "A.shaders").is_file())

    def test_several_stores_need_an_explicit_stem(self):
        code_store(self.session / "OTHER0001_01.00.code", [1])
        code, _, _ = run("--root", self.root, "merge", self.session)
        self.assertIn("--stem", code)
        self.assertEqual(run("--root", self.root, "--stem", STEM, "merge", self.session)[0], 0)

    def test_tessellation_layouts_must_agree(self):
        with open(self.session / (STEM + ".kpm"), "a", encoding="utf-8") as out:
            out.write("T 00000000000000aa a=1 b=2\n")
        run("--root", self.root, "merge", self.session)
        other = self.session.parent / "other" / "_PipelineCache"
        other.mkdir(parents=True)
        code_store(other / (STEM + ".code"), [0xC3])
        manifest(other / (STEM + ".kpm"), [], [], tail="T 00000000000000aa a=1 b=3\n")
        code, _, _ = run("--root", self.root, "merge", other)
        self.assertIn("incompatible tessellation", code)


class StampStoreTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name) / "store"
        self.cache = Path(self.folder.name) / "game" / "_PipelineCache"
        self.cache.mkdir(parents=True)
        code_store(self.cache / (STEM + ".code"), [0xA1])
        manifest(self.cache / (STEM + ".kpm"), [module(1, 0xA1)], [])
        run("--root", self.root, "merge", self.cache)
        patcher = unittest.mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("KYTY_NATIVE_RT", None)

    def write_bin(self, folder, size, signature=SIGNATURE):
        path = Path(folder) / (TITLE + ".bin")
        path.write_bytes(signature + bytes(size))
        return path

    def write_store(self, folder, stamp=STAMP, grow=0):
        path = Path(folder) / (TITLE + ".shaders")
        path.write_bytes(struct.pack("<Q", int(stamp, 16)) + bytes(18 + grow))
        return path

    def test_prepare_builds_a_session_folder_from_shared_and_by_stamp(self):
        by_stamp = self.root / "by-stamp" / STAMP
        by_stamp.mkdir(parents=True)
        self.write_bin(by_stamp, 64)
        self.write_store(by_stamp)
        session = Path(self.folder.name) / "fresh" / "_PipelineCache"
        code, out, _ = run("--root", self.root, "prepare", session, "--stamp", STAMP)
        self.assertEqual(code, 0, out)
        self.assertTrue((session / (STEM + ".code")).is_file())
        shared = session / (STEM + ".shared.kpm")
        self.assertEqual(cache_store.is_link(shared), symlinks_allowed())
        self.assertEqual(shared.read_bytes(), (self.root / "shared" / (STEM + ".shared.kpm")).read_bytes())
        self.assertTrue(cache_store.is_link(session / (STEM + ".compute-v1")))
        self.assertTrue((session / (TITLE + ".bin")).is_file())
        self.assertTrue((session / (TITLE + ".shaders")).is_file())
        self.assertEqual((session / ".rt-profile").read_text().strip(), "default")
        self.assertEqual(os.path.realpath(session / (STEM + ".compute-v1")), os.path.realpath(self.root / "compute-binaries"))
        self.assertIn("precooked", out)

    def test_prepare_copies_the_shared_manifest_where_links_are_not_allowed(self):
        session = Path(self.folder.name) / "fresh" / "_PipelineCache"
        symlink = os.symlink

        def folder_links_only(source, link, *args, **kwargs):
            if os.path.isfile(source):
                raise PermissionError("no file links here")
            return symlink(source, link, *args, **kwargs)

        with unittest.mock.patch.object(cache_store.os, "symlink", side_effect=folder_links_only):
            code, out, _ = run("--root", self.root, "prepare", session, "--stamp", STAMP)
        self.assertEqual(code, 0, out)
        self.assertIn("shared manifest copied", out)
        shared = session / (STEM + ".shared.kpm")
        self.assertFalse(cache_store.is_link(shared))
        self.assertEqual(shared.read_bytes(), (self.root / "shared" / (STEM + ".shared.kpm")).read_bytes())
        self.assertFalse(any(name.startswith(".kpm-") for name in os.listdir(session)))

    def test_prepare_says_so_when_nothing_is_precooked_for_the_stamp(self):
        session = Path(self.folder.name) / "fresh" / "_PipelineCache"
        code, out, _ = run("--root", self.root, "prepare", session, "--stamp", STAMP)
        self.assertEqual(code, 0)
        self.assertIn("nothing precooked", out)
        self.assertIn("compute-binaries is empty", out)

    def test_prepare_for_a_new_stamp_counts_the_driver_binaries_it_reuses(self):
        binaries = self.root / "compute-binaries"
        binaries.mkdir()
        for key in (1, 2):
            (binaries / f"00000000000000d1-{key:016x}.bin").write_bytes(b"binary")
        (binaries / "notes.txt").write_bytes(b"not a binary")
        session = Path(self.folder.name) / "fresh" / "_PipelineCache"
        code, out, _ = run("--root", self.root, "prepare", session, "--stamp", STAMP)
        self.assertEqual(code, 0)
        self.assertIn("nothing precooked", out)
        self.assertIn("the 2 driver binaries of compute-binaries serve each pipeline whose input did not change", out)

    def test_prepare_refuses_a_linked_folder(self):
        target = Path(self.folder.name) / "elsewhere"
        target.mkdir()
        link = Path(self.folder.name) / "link"
        folder_link(target, link)
        code, _, _ = run("--root", self.root, "prepare", link, "--stamp", STAMP)
        self.assertIn("is a link", code)

    def test_prepare_needs_a_shared_store(self):
        code, _, _ = run("--root", Path(self.folder.name) / "empty", "--stem", STEM, "prepare",
                         Path(self.folder.name) / "x", "--stamp", STAMP)
        self.assertIn("run init or merge first", code)

    def test_checkpoint_keeps_the_progress_of_a_matching_stamp(self):
        self.write_store(self.cache, grow=0)
        self.write_bin(self.cache, 128)
        self.assertEqual(run("--root", self.root, "checkpoint", self.cache, "--stamp", STAMP)[0], 0)
        kept = self.root / "by-stamp" / STAMP
        self.assertTrue((kept / (TITLE + ".shaders")).is_file())
        self.assertEqual((kept / (TITLE + ".bin")).stat().st_size, len(SIGNATURE) + 128)

    def test_checkpoint_ignores_a_store_of_another_stamp(self):
        self.write_store(self.cache, stamp="0x00000000000000ff")
        run("--root", self.root, "checkpoint", self.cache, "--stamp", STAMP)
        self.assertFalse((self.root / "by-stamp" / STAMP).exists())

    def test_checkpoint_never_replaces_a_bigger_binary_cache(self):
        kept = self.root / "by-stamp" / STAMP
        kept.mkdir(parents=True)
        self.write_bin(kept, 500)
        self.write_store(self.cache)
        self.write_bin(self.cache, 100)
        run("--root", self.root, "checkpoint", self.cache, "--stamp", STAMP)
        self.assertEqual((kept / (TITLE + ".bin")).stat().st_size, len(SIGNATURE) + 500)

    def test_checkpoint_ignores_a_binary_cache_without_a_driver_signature(self):
        self.write_store(self.cache)
        (self.cache / (TITLE + ".bin")).write_bytes(b"garbage" * 20)
        run("--root", self.root, "checkpoint", self.cache, "--stamp", STAMP)
        self.assertFalse((self.root / "by-stamp" / STAMP / (TITLE + ".bin")).exists())

    def test_recover_does_not_save_a_first_store_that_may_be_cut(self):
        self.write_store(self.cache)
        self.write_bin(self.cache, 128)
        run("--root", self.root, "checkpoint", self.cache, "--stamp", STAMP, "--recover")
        kept = self.root / "by-stamp" / STAMP
        self.assertFalse((kept / (TITLE + ".shaders")).exists())
        self.assertTrue((kept / (TITLE + ".bin")).is_file())

    def test_emulated_profile_has_its_own_folder(self):
        (self.cache / ".rt-profile").write_text("emulated\n")
        self.write_bin(self.cache, 64)
        self.write_store(self.cache)
        run("--root", self.root, "checkpoint", self.cache, "--stamp", STAMP)
        self.assertTrue((self.root / "by-stamp" / STAMP / "rt-emulated" / (TITLE + ".bin")).is_file())
        self.assertFalse((self.root / "by-stamp" / STAMP / (TITLE + ".bin")).exists())

    def test_merge_with_a_build_stamp_also_checkpoints(self):
        self.write_store(self.cache)
        self.write_bin(self.cache, 64)
        run("--root", self.root, "merge", self.cache, "--stamp", STAMP)
        self.assertTrue((self.root / "by-stamp" / STAMP / (TITLE + ".bin")).is_file())

    def test_import_stamp_moves_compute_binaries_into_the_shared_folder(self):
        binaries = self.cache / (STEM + ".compute-v1")
        binaries.mkdir()
        name = "0123456789abcdef-fedcba9876543210.bin"
        (binaries / name).write_bytes(b"binary")
        (binaries / "notes.txt").write_bytes(b"left alone")
        self.write_bin(self.cache, 64)
        code, out, _ = run("--root", self.root, "import-stamp", self.cache, "--stamp", STAMP)
        self.assertEqual(code, 0)
        self.assertIn("1 compute binaries imported", out)
        self.assertEqual((self.root / "compute-binaries" / name).read_bytes(), b"binary")
        self.assertTrue(cache_store.is_link(self.cache / (STEM + ".compute-v1")))
        self.assertTrue((self.root / "by-stamp" / STAMP / (TITLE + ".bin")).is_file())

    def test_import_stamp_notes_already_linked_compute_binaries(self):
        work = Path(self.folder.name) / "work" / "_PipelineCache"
        self.assertEqual(run("--root", self.root, "prepare", work, "--stamp", STAMP)[0], 0)
        name = "0123456789abcdef-fedcba9876543210.bin"
        (work / (STEM + ".compute-v1") / name).write_bytes(b"binary")
        self.write_bin(work, 64)
        code, out, _ = run("--root", self.root, "import-stamp", work, "--stamp", STAMP)
        self.assertEqual(code, 0)
        self.assertIn("already linked", out)
        self.assertNotIn("0 compute binaries imported", out)
        self.assertEqual((self.root / "compute-binaries" / name).read_bytes(), b"binary")

    def test_import_stamp_moves_shared_records_too(self):
        binaries = self.cache / (STEM + ".compute-v1")
        binaries.mkdir()
        record = "0123456789abcdef-000000000000000a.rec"
        (binaries / record).write_bytes(b"record")
        self.write_bin(self.cache, 64)
        code, out, _ = run("--root", self.root, "import-stamp", self.cache, "--stamp", STAMP)
        self.assertEqual(code, 0)
        self.assertIn("1 compute binaries imported", out)
        self.assertEqual((self.root / "compute-binaries" / record).read_bytes(), b"record")

    def test_prepare_also_copies_a_store_written_for_another_device(self):
        by_stamp = self.root / "by-stamp" / STAMP
        by_stamp.mkdir(parents=True)
        (by_stamp / (TITLE + ".00112233aabbccdd.shaders")).write_bytes(b"other device")
        session = Path(self.folder.name) / "fresh" / "_PipelineCache"
        run("--root", self.root, "prepare", session, "--stamp", STAMP)
        self.assertTrue((session / (TITLE + ".00112233aabbccdd.shaders")).is_file())

    def test_signature_reads_the_device_a_session_ran_on(self):
        self.write_bin(self.cache, 64)
        code, out, _ = run("--root", self.root, "signature", self.cache)
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), SIGNATURE[len(b"KytyPC2:"):].decode().strip())

    def test_checkpoint_and_signature_accept_sets3_driver_cache(self):
        sets3_sig = SIGNATURE[:-1] + b":sets3\n"
        self.write_store(self.cache)
        self.write_bin(self.cache, 128, signature=sets3_sig)
        code, out, _ = run("--root", self.root, "signature", self.cache)
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), sets3_sig[len(b"KytyPC2:"):].decode().strip())
        run("--root", self.root, "checkpoint", self.cache, "--stamp", STAMP)
        kept = self.root / "by-stamp" / STAMP / (TITLE + ".bin")
        self.assertTrue(kept.is_file())
        self.assertEqual(kept.stat().st_size, len(sets3_sig) + 128)
        self.write_bin(self.cache, 512, signature=SIGNATURE)
        run("--root", self.root, "checkpoint", self.cache, "--stamp", STAMP)
        self.assertEqual(kept.stat().st_size, len(sets3_sig) + 128)
        self.write_bin(self.cache, 512, signature=sets3_sig)
        run("--root", self.root, "checkpoint", self.cache, "--stamp", STAMP)
        self.assertEqual(kept.stat().st_size, len(sets3_sig) + 512)

    def test_signature_without_a_driver_cache_is_an_error(self):
        code, _, _ = run("--root", self.root, "signature", self.cache)
        self.assertIn("no driver cache", code)

    def test_status_lists_every_part(self):
        self.write_bin(self.cache, 64)
        run("--root", self.root, "import-stamp", self.cache, "--stamp", STAMP)
        code, out, _ = run("--root", self.root, "status")
        self.assertEqual(code, 0)
        self.assertIn("shared: 1 shaders, 1 modules, 0 pipelines", out)
        self.assertIn(os.path.join("by-stamp", STAMP), out)


class BinaryIndexTest(unittest.TestCase):
    DEVICE = "00000000000000d1"

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name) / "store"
        session = Path(self.folder.name) / "game" / "_PipelineCache"
        session.mkdir(parents=True)
        code_store(session / (STEM + ".code"), [0xA1])
        manifest(session / (STEM + ".kpm"), [module(1, 0xA1)], [])
        run("--root", self.root, "merge", session)
        patcher = unittest.mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("KYTY_NATIVE_RT", None)
        self.kept = f"{self.DEVICE}-0000000000000001.bin"
        self.stale = f"{self.DEVICE}-0000000000000002.bin"
        self.foreign = "00000000000000d2-0000000000000003.bin"
        (self.root / "compute-binaries").mkdir()
        for name in (self.kept, self.stale, self.foreign):
            (self.root / "compute-binaries" / name).write_bytes(b"x" * 10)
        (self.root / "by-stamp" / STAMP).mkdir(parents=True)
        self.log = Path(self.folder.name) / "pass.log"
        self.log.write_text(f"kyty_precache: compute binary index {self.DEVICE} 1\n"
                            f"kyty_precache: compute binary key {self.kept}\n")
        self.manifest = self.root / "shared" / (STEM + ".shared.kpm")

    def index(self, *extra):
        return run("--root", self.root, "index-binaries", "--stamp", STAMP, "--manifest", self.manifest, *extra, self.log)

    def test_index_then_gc_removes_only_unreferenced_binaries_of_the_same_device(self):
        code, out, _ = self.index()
        self.assertEqual(code, 0, out)
        index = self.root / "by-stamp" / STAMP / cache_store.BINARY_INDEX
        self.assertEqual(index.read_text().splitlines()[1:], [self.kept])
        self.assertEqual(run("--root", self.root, "gc", "--stamp", STAMP, "--dry-run")[0], 0)
        self.assertTrue((self.root / "compute-binaries" / self.stale).exists())
        code, out, _ = run("--root", self.root, "gc", "--stamp", STAMP)
        self.assertIn("1 removed", out)
        remaining = {path.name for path in (self.root / "compute-binaries").iterdir()}
        self.assertEqual(remaining, {self.kept, self.foreign})

    def test_gc_removes_the_records_only_unreferenced_binaries_used(self):
        folder = self.root / "compute-binaries"
        shared, own, orphan = (f"{self.DEVICE}-{value:016x}.rec" for value in (0xA, 0xB, 0xC))
        foreign = "00000000000000d2-000000000000000d.rec"
        (folder / self.kept).write_bytes(compute_index([(4, 0xA)]))
        (folder / self.stale).write_bytes(compute_index([(4, 0xA), (4, 0xB)]))
        for name in (shared, own, orphan, foreign):
            (folder / name).write_bytes(b"blob")
        self.assertEqual(self.index()[0], 0)
        code, out, _ = run("--root", self.root, "gc", "--stamp", STAMP)
        self.assertEqual(code, 0, out)
        self.assertIn("1 shared records kept", out)
        self.assertIn("3 removed", out)
        self.assertEqual({path.name for path in folder.iterdir()}, {self.kept, self.foreign, shared, foreign})

    def test_gc_without_an_index_removes_nothing(self):
        code, _, _ = run("--root", self.root, "gc", "--stamp", STAMP)
        self.assertIn("no binary removed", code)
        self.assertEqual(len(list((self.root / "compute-binaries").iterdir())), 3)

    def test_index_is_refused_when_the_manifest_moved(self):
        stale = Path(self.folder.name) / "old.kpm"
        stale.write_text("# kyty pipeline manifest v1\n")
        code, _, err = run("--root", self.root, "index-binaries", "--stamp", STAMP, "--manifest", stale, self.log)
        self.assertEqual(code, 1)
        self.assertIn("manifest changed", err)

    def test_incomplete_log_is_refused(self):
        self.log.write_text(f"kyty_precache: compute binary index {self.DEVICE} 2\n"
                            f"kyty_precache: compute binary key {self.kept}\n")
        code, _, err = self.index()
        self.assertEqual(code, 1)
        self.assertIn("incomplete binary index", err)

    def test_stale_index_stops_gc(self):
        self.index()
        with open(self.manifest, "a", encoding="utf-8") as out:
            out.write(module(9, 0xA1) + "\n")
        code, _, _ = run("--root", self.root, "gc", "--stamp", STAMP)
        self.assertIn("invalid or stale", code)


@unittest.skipUnless(libraries_available(), "libzstd and libxxhash are needed")
class DropTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name) / "store"
        self.cache = Path(self.folder.name) / "game" / "_PipelineCache"
        self.cache.mkdir(parents=True)
        code_store(self.cache / (STEM + ".code"), [0xA1, 0xB2])
        manifest(self.cache / (STEM + ".kpm"), [module(1, 0xA1), module(2, 0xB2)],
                 [pipeline(1, 2), pipeline(2, 2)])
        run("--root", self.root, "merge", self.cache)
        self.store = self.cache / (TITLE + ".shaders")
        shader_store(self.store, STAMP, [module_record(0xA1, 100), module_record(0xB2, 200),
                                         pipeline_record(100, 0, 0, 0), pipeline_record(200, 0, 0, 0)])

    def records(self, path):
        digest, decompress = cache_store.xxh3(), cache_store.zstd_decompress()
        with open(path, "rb") as handle:
            header, frames = cache_store.store_frames_at(handle, digest)
            return header, [cache_store.frame_raw(handle, item, decompress) for item in frames]

    def test_drop_removes_the_module_its_pipelines_and_its_manifest_lines(self):
        code, out, _ = run("--root", self.root, "drop", "a1", "--cache", self.cache)
        self.assertEqual(code, 0, out)
        header, raws = self.records(self.store)
        self.assertEqual(header, 26)
        self.assertEqual([raw[0] for raw in raws], [cache_store.STORE_RECORD_MODULE, cache_store.STORE_RECORD_PIPELINE])
        self.assertEqual(struct.unpack_from("<Q", raws[0], 5)[0], 0xB2)
        self.assertEqual(struct.unpack_from("<Q", raws[1], 1)[0], 200)
        records = cache_store.read_code(str(self.root / "shared" / (STEM + ".code")))
        modules, pipelines = cache_store.read_kpm(str(self.root / "shared" / (STEM + ".shared.kpm")))
        self.assertEqual(set(modules), {f"{2:012x}"})
        self.assertEqual(pipelines, [pipeline(2, 2)])
        self.assertEqual(set(records), {0xA1, 0xB2})
        self.assertIn("1 modules and 1 pipelines removed out of 4 records", out)

    def test_drop_keeps_the_header_so_the_store_still_matches_its_stamp(self):
        run("--root", self.root, "drop", "0xb2", "--store", self.store)
        self.assertEqual(self.store.read_bytes()[:8], struct.pack("<Q", int(STAMP, 16)))
        self.assertEqual(len(self.records(self.store)[1]), 2)

    def test_drop_of_an_unknown_hash_leaves_the_store_byte_identical(self):
        before = self.store.read_bytes()
        run("--root", self.root, "drop", "ff", "--store", self.store)
        self.assertEqual(self.store.read_bytes(), before)

    def test_drop_cuts_an_incomplete_tail_when_it_rewrites_the_store(self):
        with open(self.store, "ab") as out:
            out.write(b"\x10\x00\x00")
        code, out, _ = run("--root", self.root, "drop", "a1", "--store", self.store)
        self.assertIn("bytes of incomplete tail removed", out)
        self.assertEqual(len(self.records(self.store)[1]), 2)

    def test_drop_by_stamp_reaches_the_kept_store(self):
        kept = self.root / "by-stamp" / STAMP
        kept.mkdir(parents=True)
        shutil_copy = (kept / (TITLE + ".shaders"))
        shutil_copy.write_bytes(self.store.read_bytes())
        run("--root", self.root, "drop", "a1", "--stamp", STAMP)
        self.assertEqual(len(self.records(shutil_copy)[1]), 2)
        self.assertEqual(len(self.records(self.store)[1]), 4)


class SeedTest(unittest.TestCase):
    BINARY = "00000000000000d1-0000000000000001.bin"
    CACHE = Path("GLCache") / "a" / "b" / "TITLE00010.bin"

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.source = Path(self.folder.name) / "old"
        self.root = Path(self.folder.name) / "new"
        (self.source / "compute-binaries").mkdir(parents=True)
        (self.source / "compute-binaries" / self.BINARY).write_bytes(b"driver binary")
        (self.source / "compute-binaries" / "half.bin.1.tmp").write_bytes(b"partial")
        cache = self.source / "nvcache" / self.CACHE
        cache.parent.mkdir(parents=True)
        cache.write_bytes(b"driver cache")

    def seed(self):
        return run("--root", self.root, "seed", "--from", self.source)

    def test_seed_links_the_binaries_and_copies_the_driver_cache(self):
        code, out, _ = self.seed()
        self.assertEqual(code, 0, out)
        self.assertIn("1 binaries linked", out)
        self.assertIn("driver cache copied (1 files)", out)
        source, target = self.source / "compute-binaries" / self.BINARY, self.root / "compute-binaries" / self.BINARY
        self.assertEqual(os.stat(source).st_ino, os.stat(target).st_ino)
        self.assertFalse((self.root / "compute-binaries" / "half.bin.1.tmp").exists())
        cache = self.root / "nvcache" / self.CACHE
        self.assertEqual(cache.read_bytes(), b"driver cache")
        self.assertNotEqual(os.stat(cache).st_ino, os.stat(self.source / "nvcache" / self.CACHE).st_ino)

    def test_seed_links_the_shared_records_too(self):
        record = "00000000000000d1-000000000000000a.rec"
        (self.source / "compute-binaries" / record).write_bytes(b"record")
        code, out, _ = self.seed()
        self.assertEqual(code, 0, out)
        self.assertIn("2 binaries linked", out)
        self.assertEqual(os.stat(self.source / "compute-binaries" / record).st_ino,
                         os.stat(self.root / "compute-binaries" / record).st_ino)

    def test_a_second_seed_changes_nothing(self):
        self.seed()
        code, out, _ = self.seed()
        self.assertEqual(code, 0, out)
        self.assertIn("0 binaries linked, 0 copied, 1 already here", out)
        self.assertIn("driver cache already the same", out)

    def test_the_store_keeps_its_driver_binaries_when_a_precook_replaces_one(self):
        self.seed()
        target = self.root / "compute-binaries" / self.BINARY
        replacement = target.with_name("replacement.tmp")
        replacement.write_bytes(b"recompiled")
        os.replace(replacement, target)
        self.assertEqual((self.source / "compute-binaries" / self.BINARY).read_bytes(), b"driver binary")

    def test_seed_refuses_a_store_with_another_driver_cache(self):
        other = self.root / "nvcache" / self.CACHE
        other.parent.mkdir(parents=True)
        other.write_bytes(b"another driver cache")
        code, _, _ = self.seed()
        self.assertIn("already holds another driver cache", code)
        self.assertFalse((self.root / "compute-binaries" / self.BINARY).exists())
        self.assertEqual(other.read_bytes(), b"another driver cache")

    def test_seed_fills_an_empty_driver_cache_folder(self):
        (self.root / "nvcache" / "GLCache").mkdir(parents=True)
        code, out, _ = self.seed()
        self.assertEqual(code, 0, out)
        self.assertEqual((self.root / "nvcache" / self.CACHE).read_bytes(), b"driver cache")

    def test_seed_waits_for_no_gc(self):
        (self.root / "shared").mkdir(parents=True)
        with cache_store.file_lock(self.root / "shared" / ".compute-binary-gc.lock"):
            code, _, _ = self.seed()
        self.assertIn("a gc holds the binary lock", code)
        self.assertFalse((self.root / "compute-binaries").exists())
        self.assertEqual(self.seed()[0], 0)

    def test_seed_refuses_its_own_store(self):
        code, _, _ = run("--root", self.source, "seed", "--from", self.source)
        self.assertIn("the source is this store", code)

    def test_seed_refuses_a_source_without_driver_results(self):
        empty = Path(self.folder.name) / "empty"
        empty.mkdir()
        code, _, _ = run("--root", self.root, "seed", "--from", empty)
        self.assertIn("no compute-binaries and no nvcache", code)


@unittest.skipUnless(libraries_available(), "libzstd and libxxhash are needed")
class ShareBinariesTest(unittest.TestCase):
    DEVICE = "00000000000000d1"

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name) / "store"
        self.binaries = self.root / "compute-binaries"
        self.binaries.mkdir(parents=True)
        self.digest = cache_store.xxh3()

    def inline(self, name, blobs, checksums=None):
        sums = checksums or [self.digest(blob, len(blob)) for blob in blobs]
        entries = [(len(blob), value) for blob, value in zip(blobs, sums)]
        (self.binaries / name).write_bytes(compute_index(entries, b"KYTYCB1\0") + b"".join(blobs))
        return entries

    def test_share_moves_each_record_out_once(self):
        dictionary, first, second = b"dictionary" * 64, b"first pipeline", b"second pipeline"
        names = [f"{self.DEVICE}-{key:016x}.bin" for key in (1, 2)]
        entries = [self.inline(names[0], [first, dictionary]), self.inline(names[1], [second, dictionary])]
        code, out, _ = run("--root", self.root, "share-binaries")
        self.assertEqual(code, 0, out)
        self.assertIn("2 binaries now share their records, 0 left as they were", out)
        for name, table in zip(names, entries):
            self.assertEqual((self.binaries / name).read_bytes(), compute_index(table))
        records = {path.name: path.read_bytes() for path in self.binaries.glob("*.rec")}
        self.assertEqual(records, {f"{self.DEVICE}-{self.digest(blob, len(blob)):016x}.rec": blob
                                   for blob in (dictionary, first, second)})

    def test_share_leaves_a_damaged_or_shared_binary_alone(self):
        damaged = f"{self.DEVICE}-{1:016x}.bin"
        self.inline(damaged, [b"payload"], [1234])
        before = (self.binaries / damaged).read_bytes()
        shared = f"{self.DEVICE}-{2:016x}.bin"
        (self.binaries / shared).write_bytes(compute_index([(4, 0xA)]))
        code, out, _ = run("--root", self.root, "share-binaries")
        self.assertEqual(code, 0, out)
        self.assertIn("0 binaries now share their records, 2 left as they were", out)
        self.assertEqual((self.binaries / damaged).read_bytes(), before)
        self.assertEqual(list(self.binaries.glob("*.rec")), [])


class DriverCacheEnvTest(unittest.TestCase):
    def test_exports_a_stable_key_and_drops_display(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, _ = run("--root", folder, "driver-cache-env", "--app-name", "anyapp", "--size-gib", "2")
        lines = out.splitlines()
        self.assertEqual(code, 0)
        self.assertEqual(lines[0], "unset DISPLAY XAUTHORITY")
        self.assertIn("export __GL_SHADER_DISK_CACHE_APP_NAME=anyapp", lines)
        self.assertIn(f"export __GL_SHADER_DISK_CACHE_SIZE={2 * 1024 ** 3}", lines)
        self.assertTrue(any(line.startswith("export __GL_SHADER_DISK_CACHE_PATH=") and shlex.split(line)[1].endswith("nvcache")
                            for line in lines))

    def test_quotes_a_root_with_spaces(self):
        with tempfile.TemporaryDirectory() as folder:
            root = os.path.join(folder, "a b")
            _, out, _ = run("--root", root, "driver-cache-env")
        self.assertIn("'", [line for line in out.splitlines() if "CACHE_PATH" in line][0])


class ShaderStoreTieBreakerAndDropIndexTest(unittest.TestCase):
    def test_find_matching_shader_store_prefers_base_on_equal_mtime_ns(self):
        with tempfile.TemporaryDirectory() as folder:
            stamp = "0123456789abcdef"
            header = struct.pack("<Q", int(stamp, 16)) + b"payload"
            base = os.path.join(folder, "PPSA00001.shaders")
            hashed = os.path.join(folder, "PPSA00001.aaaaaaaaaaaaaaaa.shaders")
            for p in (base, hashed):
                Path(p).write_bytes(header)
            os.utime(base, ns=(1_700_000_000_123_456_789, 1_700_000_000_123_456_789))
            os.utime(hashed, ns=(1_700_000_000_123_456_789, 1_700_000_000_123_456_789))
            self.assertEqual(cache_store.find_matching_shader_store(folder, "PPSA00001", stamp), base)

    @unittest.skipUnless(libraries_available(), "libzstd and libxxhash are needed")
    def test_drop_from_store_removes_stale_idx(self):
        with tempfile.TemporaryDirectory() as folder:
            digest = cache_store.xxh3()
            store_path = Path(folder) / "PPSA00001.shaders"
            idx_path = Path(str(store_path) + ".idx")
            header = struct.pack("<Q", 0x1111222233334444) + b"hdr"
            raw = bytearray([cache_store.STORE_RECORD_MODULE, 0, 0, 0, 0])
            raw += struct.pack("<QII", 0xCAFEBABE, 0, 0)
            raw += struct.pack("<I", 0)
            raw += struct.pack("<Q", 0x1234)
            payload = compress(bytes(raw))
            frame = cache_store.STORE_FRAME.pack(len(payload), len(raw), digest(payload, len(payload))) + payload
            store_path.write_bytes(header + frame)
            idx_path.write_bytes(b"stale-index")
            result = cache_store.drop_from_store(str(store_path), {0xCAFEBABE})
            self.assertEqual(result, (1, 1, 0, 0))
            self.assertFalse(idx_path.exists())

    def test_file_lock_allows_concurrent_shared_locks_and_blocks_exclusive(self):
        with tempfile.TemporaryDirectory() as folder:
            lock_path = os.path.join(folder, "lock")
            with cache_store.file_lock(lock_path, exclusive=False, wait=False):
                with cache_store.file_lock(lock_path, exclusive=False, wait=False):
                    with self.assertRaises(BlockingIOError):
                        with cache_store.file_lock(lock_path, exclusive=True, wait=False):
                            pass
            with cache_store.file_lock(lock_path, exclusive=True, wait=False):
                with self.assertRaises(BlockingIOError):
                    with cache_store.file_lock(lock_path, exclusive=False, wait=False):
                        pass

    def test_link_binary_falls_back_to_replace_when_hardlinks_unsupported(self):
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "src.bin")
            target = os.path.join(folder, "dst.bin")
            Path(source).write_bytes(b"payload")
            original_link = os.link

            def deny_link(src, dst):
                raise OSError(errno.EINVAL, "hardlinks unsupported")

            os.link = deny_link
            try:
                self.assertEqual(cache_store.link_binary(source, target), "copied")
                self.assertEqual(Path(target).read_bytes(), b"payload")
                self.assertEqual(cache_store.link_binary(source, target), "present")
            finally:
                os.link = original_link

    def test_checkpoint_preserves_profile_hashed_store_name(self):
        with tempfile.TemporaryDirectory() as folder:
            root = os.path.join(folder, "store")
            cache = os.path.join(folder, "cache")
            os.makedirs(cache)
            stamp = "0x1122334455667788"
            hashed_name = "PPSA00001.0123456789abcdef.shaders"
            Path(cache, hashed_name).write_bytes(struct.pack("<Q", int(stamp, 16)) + b"data")
            store = cache_store.Store(root, stem="PPSA00001_01.000", title="PPSA00001")
            cache_store.checkpoint(store, cache, stamp, recovering=False)
            saved = os.path.join(store.binary_dir(stamp, "default"), hashed_name)
            self.assertTrue(os.path.isfile(saved))
            self.assertFalse(os.path.exists(os.path.join(store.binary_dir(stamp, "default"), "PPSA00001.shaders")))

    def test_cmd_gc_retains_binaries_for_profile_hashed_sibling_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            root = os.path.join(folder, "store")
            store = cache_store.Store(root, stem="PPSA00001_01.000", title="PPSA00001")
            os.makedirs(store.shared)
            os.makedirs(store.compute_binaries)
            cache_store.write_kpm(store.kpm, {}, [], {})
            digest = cache_store.manifest_digest(store.kpm)
            stamp = "0x1122334455667788"
            device = "0123456789abcdef"
            default_key = f"{device}-0000000000000001.bin"
            emulated_key = f"{device}-0000000000000002.bin"
            stale_key = f"{device}-0000000000000003.bin"
            for name in (default_key, emulated_key, stale_key):
                Path(store.compute_binaries, name).write_bytes(b"bin")
            default_dir = store.binary_dir(stamp, "default")
            emulated_dir = store.binary_dir(stamp, "emulated")
            os.makedirs(default_dir)
            os.makedirs(emulated_dir)
            Path(default_dir, "PPSA00001.shaders").write_bytes(struct.pack("<Q", int(stamp, 16)) + b"def")
            Path(emulated_dir, "PPSA00001.aaaaaaaaaaaaaaaa.shaders").write_bytes(struct.pack("<Q", int(stamp, 16)) + b"emu")
            Path(default_dir, cache_store.BINARY_INDEX).write_text(
                f"{stamp} {digest} default {device} 1\n{default_key}\n", encoding="ascii"
            )
            Path(emulated_dir, cache_store.BINARY_INDEX).write_text(
                f"{stamp} {digest} emulated {device} 1\n{emulated_key}\n", encoding="ascii"
            )
            args = argparse.Namespace(root=root, stem=store.stem, title=store.title, stamp=stamp, index=None, also_index=[], dry_run=False)
            with unittest.mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("KYTY_NATIVE_RT", None)
                with contextlib.redirect_stdout(io.StringIO()):
                    cache_store.cmd_gc(args)
            self.assertTrue(os.path.isfile(os.path.join(store.compute_binaries, default_key)))
            self.assertTrue(os.path.isfile(os.path.join(store.compute_binaries, emulated_key)))
            self.assertFalse(os.path.exists(os.path.join(store.compute_binaries, stale_key)))

    def test_startup_gate_verdict_flags_untolerated_compute_failures(self):
        import startup_gate
        summary = {
            "compiles": {},
            "refused": 0,
            "loaded_mb": 100.0,
            "invalidated": False,
            "release": "partial",
            "elapsed": 1.0,
            "unresolved": (0, 0, 0, 0),
            "unresolved_reasons": {("compute", "traversal_failed"): 1},
            "startup": (0, 100, 0, 0, 500, 0, 0, 600, 2),
        }
        problems = startup_gate.verdict(summary, 0, False, {"traversal_failed"}, 1000, 60.0)
        self.assertIn("2 compute pipelines failed", problems)
        summary["startup"] = (0, 100, 0, 0, 500, 0, 0, 600, 1)
        self.assertEqual(startup_gate.verdict(summary, 0, False, {"traversal_failed"}, 1000, 60.0), [])

    @unittest.skipUnless(libraries_available(), "libzstd and libxxhash are needed")
    def test_cmd_drop_by_stamp_reaches_profile_hashed_store(self):
        with tempfile.TemporaryDirectory() as folder:
            root = os.path.join(folder, "store")
            store = cache_store.Store(root, stem="PPSA00001_01.000", title="PPSA00001")
            os.makedirs(store.shared)
            cache_store.write_kpm(store.kpm, {}, [], {})
            stamp = "0x1122334455667788"
            binary_dir = store.binary_dir(stamp, "default")
            os.makedirs(binary_dir)
            digest = cache_store.xxh3()
            hashed_path = Path(binary_dir) / "PPSA00001.0123456789abcdef.shaders"
            header = struct.pack("<Q", int(stamp, 16)) + b"hdr"
            raw = bytearray([cache_store.STORE_RECORD_MODULE, 0, 0, 0, 0])
            raw += struct.pack("<QII", 0xDEADBEEF, 0, 0)
            raw += struct.pack("<I", 0)
            raw += struct.pack("<Q", 0x1234)
            payload = compress(bytes(raw))
            frame = cache_store.STORE_FRAME.pack(len(payload), len(raw), digest(payload, len(payload))) + payload
            hashed_path.write_bytes(header + frame)
            code, out, _ = run("--root", root, "--stem", store.stem, "--title", store.title, "drop", "0xdeadbeef", "--stamp", stamp)
            self.assertEqual(code, 0)
            self.assertIn("1 modules", out)
            self.assertEqual(hashed_path.read_bytes(), header)

    def test_init_merges_sibling_shader_order_and_prepare_copies_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = os.path.join(folder, "store")
            inv_a = Path(folder) / "inv_a"
            inv_b = Path(folder) / "inv_b"
            inv_a.mkdir()
            inv_b.mkdir()
            code_a = inv_a / f"{STEM}.code"
            code_store(code_a, [0x1111, 0x2222])
            (inv_a / "shader-order.txt").write_text(
                "# kyty shader order v1\n"
                "0000000000001111 1 5 10\n"
                "0000000000002222 1 2 10\n",
                encoding="utf-8",
            )
            order_b = inv_b / "extra.order"
            order_b.write_text(
                "# kyty shader order v1\n"
                "0000000000001111 0 0 1\n",
                encoding="utf-8",
            )
            kpm = inv_a / "a.kpm"
            manifest(kpm, [module(1, 0x1111), module(2, 0x2222)], [])
            code, _, err = run("--root", root, "--stem", STEM, "init", "--code", code_a, "--kpm", kpm, "--order", order_b)
            self.assertEqual(code, 0, err)
            shared_order = Path(root) / "shared" / f"{STEM}.order"
            self.assertEqual(shared_order.read_text(encoding="utf-8").splitlines(), [
                "# kyty shader order v1",
                "0000000000001111 0 0 1",
                "0000000000002222 1 2 10",
            ])
            cache = Path(folder) / "work" / "_PipelineCache"
            code, _, err = run("--root", root, "--stem", STEM, "prepare", cache, "--stamp", STAMP)
            self.assertEqual(code, 0, err)
            self.assertEqual((cache / f"{STEM}.order").read_text(encoding="utf-8"),
                             shared_order.read_text(encoding="utf-8"))

    def test_order_validation_and_normalized_sibling_dedupe(self):
        with tempfile.TemporaryDirectory() as folder:
            root = os.path.join(folder, "store")
            inv = Path(folder) / "inv"
            inv.mkdir()
            code_a = inv / f"{STEM}.code"
            code_store(code_a, [0x1111])
            sibling = inv / "shader-order.txt"
            sibling.write_text("# kyty shader order v1\n0000000000001111 1 0 1\n", encoding="utf-8")
            kpm = inv / "a.kpm"
            manifest(kpm, [module(1, 0x1111)], [])
            non_norm = os.path.join(str(inv), ".", "shader-order.txt")
            code, _, err = run("--root", root, "--stem", STEM, "init", "--code", code_a, "--kpm", kpm, "--order", non_norm)
            self.assertEqual(code, 0, err)

            bad_utf8 = inv / "bad-utf8.order"
            bad_utf8.write_bytes(b"# kyty shader order v1\n\xff\xfe\n")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                with self.assertRaises(SystemExit) as ctx:
                    cache_store.read_shader_order(bad_utf8)
                gc.collect()
            self.assertEqual([w for w in caught if issubclass(w.category, ResourceWarning)], [])
            bad_utf8.unlink()
            self.assertIn("UTF-8", str(ctx.exception))

            for line in ("0000000000000001 1 4294967296 1\n", "0000000000000001 1 0 4294967296\n"):
                bad = inv / "bad.order"
                bad.write_text("# kyty shader order v1\n" + line, encoding="utf-8")
                with self.assertRaises(SystemExit) as ctx:
                    cache_store.read_shader_order(bad)
                self.assertIn("out-of-range", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
