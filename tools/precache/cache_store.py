#!/usr/bin/env python3
import argparse
import contextlib
import ctypes
import ctypes.util
import errno
import hashlib
import os
import re
import shlex
import shutil
import stat
import struct
import sys
import tempfile
import time

if os.name == "nt":
    import _winapi
    import msvcrt

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", ctypes.c_uint32),
            ("OffsetHigh", ctypes.c_uint32),
            ("hEvent", ctypes.c_void_p),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _lock_file_ex = _kernel32.LockFileEx
    _lock_file_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_Overlapped),
    ]
    _lock_file_ex.restype = ctypes.c_int
    _unlock_file_ex = _kernel32.UnlockFileEx
    _unlock_file_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_Overlapped),
    ]
    _unlock_file_ex.restype = ctypes.c_int
    LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
    LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
    ERROR_LOCK_VIOLATION = 33
else:
    import fcntl

MAGIC = 0x3145444F4359544B
HEADER = "# kyty pipeline manifest v1"
ORDER_HEADER = "# kyty shader order v1"
COMPUTE_BINARY = re.compile(r"[0-9a-f]{16}-[0-9a-f]{16}\.bin")
COMPUTE_RECORD = re.compile(r"[0-9a-f]{16}-[0-9a-f]{16}\.rec")
COMPUTE_INLINE_MAGIC = b"KYTYCB1\0"
COMPUTE_INDEX_MAGIC = b"KYTYCB2\0"
COMPUTE_HEADER = 84
COMPUTE_ENTRY = 48
COMPUTE_MAX_ENTRIES = 16
STEM_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]*"
STAMP_VALUE = re.compile(r"0x[0-9a-f]{16}")
BINARY_INDEX = "compute-binary-keys.v1"
STORE_FRAME = struct.Struct("<IIQ")
STORE_RECORD_MODULE, STORE_RECORD_PIPELINE, STORE_RECORD_TABLE, STORE_RECORD_NATIVE = 0, 1, 3, 4
PLAIN_MODULE_ID_XOR = 0x9E3779B97F4A7C15
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
IO_REPARSE_TAG_MOUNT_POINT, IO_REPARSE_TAG_SYMLINK, IO_REPARSE_TAG_LX_SYMLINK = 0xA0000003, 0xA000000C, 0xA000001D
LINK_TAGS = {IO_REPARSE_TAG_MOUNT_POINT, IO_REPARSE_TAG_SYMLINK, IO_REPARSE_TAG_LX_SYMLINK}


@contextlib.contextmanager
def file_lock(path, exclusive=True, wait=True):
    with open(path, "a+") as handle:
        if os.name == "nt":
            osf = msvcrt.get_osfhandle(handle.fileno())
            flags = (LOCKFILE_EXCLUSIVE_LOCK if exclusive else 0) | (0 if wait else LOCKFILE_FAIL_IMMEDIATELY)
            overlapped = _Overlapped()
            if not _lock_file_ex(osf, flags, 0, 1, 0, ctypes.byref(overlapped)):
                winerror = ctypes.get_last_error()
                if not wait and winerror == ERROR_LOCK_VIOLATION:
                    raise BlockingIOError(errno.EWOULDBLOCK, "locked", path)
                raise ctypes.WinError(winerror)
        else:
            fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | (0 if wait else fcntl.LOCK_NB))
        try:
            yield
        finally:
            if os.name == "nt":
                overlapped = _Overlapped()
                _unlock_file_ex(osf, 0, 1, 0, ctypes.byref(overlapped))
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def is_link(path):
    try:
        status = os.lstat(path)
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(status.st_mode) or getattr(status, "st_reparse_tag", 0) in LINK_TAGS


def set_mode(fd, mode):
    if os.name != "nt":
        os.fchmod(fd, mode)


class Store:
    def __init__(self, root, stem=None, title=None):
        self.title_override = title
        self.root = os.path.abspath(root)
        self.shared = os.path.join(self.root, "shared")
        self.by_stamp = os.path.join(self.root, "by-stamp")
        self.compute_binaries = os.path.join(self.root, "compute-binaries")
        self.refused_path = os.path.join(self.shared, "refused.txt")
        self.lock_path = os.path.join(self.shared, ".lock")
        self.gc_lock_path = os.path.join(self.shared, ".compute-binary-gc.lock")
        self.stem = stem

    def use_stem(self, stem):
        if not re.fullmatch(STEM_PATTERN, stem or ""):
            raise SystemExit(f"expected a <title>_<version> stem, got {stem!r}")
        self.stem = stem

    def detect_stem(self, *folders):
        if self.stem:
            return
        for folder in folders:
            if folder and os.path.isdir(folder):
                stems = sorted(name[:-len(".code")] for name in os.listdir(folder)
                               if name.endswith(".code") and re.fullmatch(STEM_PATTERN + r"\.code", name))
                if len(stems) == 1:
                    self.stem = stems[0]
                    return
                if len(stems) > 1:
                    raise SystemExit(f"several .code stores in {folder}: give --stem <title>_<version>")
        raise SystemExit("no <title>_<version>.code found: give --stem <title>_<version>")

    @property
    def title(self):
        if self.title_override:
            return self.title_override
        return self.stem.rsplit("_", 1)[0] if "_" in self.stem else self.stem

    @property
    def code(self):
        return os.path.join(self.shared, self.stem + ".code")

    @property
    def kpm(self):
        return os.path.join(self.shared, self.stem + ".shared.kpm")

    @property
    def order(self):
        return os.path.join(self.shared, self.stem + ".order")

    @property
    def compute_link(self):
        return self.stem + ".compute-v1"

    @contextlib.contextmanager
    def locked(self):
        os.makedirs(self.shared, exist_ok=True)
        with file_lock(self.lock_path):
            yield

    def refused(self):
        out = set()
        if os.path.exists(self.refused_path):
            with open(self.refused_path, encoding="utf-8") as refused_file:
                for line in refused_file:
                    word = line.split("#", 1)[0].strip().lower()
                    if word:
                        out.add(int(word, 16))
        return out

    def binary_dir(self, stamp, profile):
        if not STAMP_VALUE.fullmatch(stamp):
            raise ValueError("invalid shader store stamp")
        base = os.path.join(self.by_stamp, stamp)
        return os.path.join(base, "rt-emulated") if profile == "emulated" else base


def requested_profile():
    return "emulated" if os.environ.get("KYTY_NATIVE_RT") == "0" else "default"


def session_profile(cache):
    marker = os.path.join(cache, ".rt-profile")
    if os.path.isfile(marker):
        with open(marker, encoding="ascii") as source:
            profile = source.read().strip()
        if profile not in ("emulated", "default"):
            raise ValueError(f"invalid RT profile in {marker}")
        return profile
    return "default"


def read_code(path, records=None):
    if records is None:
        records = {}
    if not os.path.exists(path):
        return records
    with open(path, "rb") as store:
        if store.read(8) != struct.pack("<Q", MAGIC):
            return records
        length = os.fstat(store.fileno()).st_size
        while len(header := store.read(16)) == 16:
            hash_, words, size = struct.unpack("<QII", header)
            if not words or size > length - store.tell():
                break
            if not hash_ or hash_ in records:
                store.seek(size, os.SEEK_CUR)
                continue
            payload = store.read(size)
            if len(payload) != size:
                break
            records[hash_] = header + payload
    return records


def write_code(path, records):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".code-")
    set_mode(fd, 0o644)
    with os.fdopen(fd, "wb") as out:
        out.write(struct.pack("<Q", MAGIC))
        for hash_ in sorted(records):
            out.write(records[hash_])
    os.replace(tmp, path)


def layout_fields(fields):
    return sorted(fields[2:], key=lambda token: token.partition("=")[0])


def read_kpm(path, layouts=None, complete_only=False):
    modules, pipelines = {}, []
    if layouts is None:
        layouts = {}
    if not os.path.exists(path):
        return modules, pipelines
    with open(path, encoding="utf-8") as manifest:
        for line in manifest:
            if complete_only and not line.endswith("\n"):
                break
            line = line.rstrip("\n")
            if line.startswith("M "):
                modules.setdefault(line.split()[1], line)
            elif line.startswith("P "):
                pipelines.append(line)
            elif line.startswith("T "):
                fields = line.split()
                if len(fields) < 2 or not re.fullmatch(r"[0-9a-fA-F]+", fields[1]):
                    raise SystemExit(f"invalid tessellation key in {path}")
                key = int(fields[1], 16)
                if key >= 1 << 64:
                    raise SystemExit(f"tessellation key out of range in {path}")
                previous = layouts.setdefault(key, line)
                if previous != line and layout_fields(previous.split()) != layout_fields(fields):
                    raise SystemExit(f"incompatible tessellation layouts for {key:016x} in {path}")
    return modules, pipelines


def module_hashes(line):
    return [int(v, 16) for v in re.findall(r"\b(?:code|back)=([0-9a-f]{16})\b", line)]


def filter_kpm(modules, pipelines, bad):
    dropped = {mid for mid, line in modules.items() if any(h in bad for h in module_hashes(line))}
    kept_modules = {mid: line for mid, line in modules.items() if mid not in dropped}
    kept_pipelines = []
    seen = set()
    refused_pipelines = 0
    for line in pipelines:
        if line in seen:
            continue
        seen.add(line)
        ids = set(re.findall(r"\b[a-z]+=([0-9a-f]{12})\b", line))
        if ids & dropped:
            refused_pipelines += 1
            continue
        kept_pipelines.append(line)
    return kept_modules, kept_pipelines, len(dropped), refused_pipelines


def write_kpm(path, modules, pipelines, layouts):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".kpm-")
    set_mode(fd, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(HEADER + "\n")
        for line in modules.values():
            out.write(line + "\n")
        for line in pipelines:
            out.write(line + "\n")
        for line in layouts.values():
            out.write(line + "\n")
    os.replace(tmp, path)


def stamp_of(build):
    header = os.path.join(build, "core", "kyty", "generated", "kytyShaderStoreStamp.h")
    try:
        with open(header, encoding="utf-8") as source:
            text = source.read()
    except OSError as error:
        raise SystemExit(f"cannot read {header}: {error.strerror}") from error
    found = re.search(r"KYTY_SHADER_STORE_STAMP\s+(0x[0-9a-fA-F]+)", text)
    if not found:
        raise SystemExit(f"no stamp in {header}")
    return f"0x{int(found.group(1), 16):016x}"


def resolve_stamp(args):
    if getattr(args, "stamp", None):
        if not STAMP_VALUE.fullmatch(args.stamp):
            raise SystemExit(f"invalid stamp {args.stamp!r}: expected 0x followed by 16 hex digits")
        return args.stamp
    if getattr(args, "build", None):
        return stamp_of(args.build)
    raise SystemExit("give --build <build folder> or --stamp <stamp>")


def merge_into_shared(store, code_paths, kpm_paths, recovering=False):
    bad = store.refused()
    with store.locked():
        records = read_code(store.code)
        original_code = set(records)
        before_code = len(records)
        for path in code_paths:
            read_code(path, records)
        removed_code = [h for h in records if h in bad]
        for h in removed_code:
            del records[h]
        layouts = {}
        modules, pipelines = read_kpm(store.kpm, layouts)
        original_layouts = len(layouts)
        original_modules = modules.copy()
        original_pipelines = pipelines.copy()
        before_m, before_p = len(modules), len(pipelines)
        for path in kpm_paths:
            m, p = read_kpm(path, layouts, complete_only=recovering)
            for mid, line in m.items():
                modules.setdefault(mid, line)
            pipelines.extend(p)
        modules, pipelines, dm, dp = filter_kpm(modules, pipelines, bad)
        if records.keys() != original_code:
            write_code(store.code, records)
        if modules != original_modules or pipelines != original_pipelines or len(layouts) != original_layouts:
            write_kpm(store.kpm, modules, pipelines, layouts)
    print(f"[cache] shared: {len(records)} shaders (+{len(records) - before_code + len(removed_code)}, "
          f"{len(removed_code)} refused removed), {len(modules)} modules (before {before_m}), "
          f"{len(pipelines)} pipelines (before {before_p}), refused removed from the manifest: {dm} modules, {dp} pipelines")


def copy_file(src, dst):
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def link_manifest(manifest, link):
    with tempfile.TemporaryDirectory(dir=os.path.dirname(link), prefix=".kpm-") as temp:
        new_link = os.path.join(temp, "link")
        try:
            os.symlink(manifest, new_link)
        except OSError:
            copy_file(manifest, link)
            return "copied"
        os.replace(new_link, link)
    return "linked"


def link_compute_binaries(store, cache):
    os.makedirs(store.compute_binaries, exist_ok=True)
    link = os.path.join(cache, store.compute_link)
    if is_link(link):
        if os.path.realpath(link) == os.path.realpath(store.compute_binaries):
            return 0
        if os.name == "nt" and stat.S_ISDIR(os.lstat(link).st_mode):
            os.rmdir(link)
        else:
            os.remove(link)
    moved = 0
    if os.path.isdir(link):
        for name in os.listdir(link):
            source = os.path.join(link, name)
            if (COMPUTE_BINARY.fullmatch(name) or COMPUTE_RECORD.fullmatch(name)) and os.path.isfile(source):
                target = os.path.join(store.compute_binaries, name)
                if os.path.exists(target):
                    os.remove(source)
                else:
                    tmp = target + f".{os.getpid()}.import.tmp"
                    shutil.copyfile(source, tmp)
                    os.replace(tmp, target)
                    os.remove(source)
                    moved += 1
        shutil.rmtree(link)
    if os.name == "nt":
        _winapi.CreateJunction(store.compute_binaries, link)
    else:
        os.symlink(store.compute_binaries, link)
    return moved


def binary_names(folder, pattern=COMPUTE_BINARY):
    if not os.path.isdir(folder):
        return set()
    with os.scandir(folder) as entries:
        return {entry.name for entry in entries
                if pattern.fullmatch(entry.name) and entry.is_file(follow_symlinks=False)}


def shared_record_names(path):
    device = os.path.basename(path).split("-", 1)[0]
    with open(path, "rb") as index:
        header = index.read(COMPUTE_HEADER)
        if len(header) != COMPUTE_HEADER or header[:len(COMPUTE_INDEX_MAGIC)] != COMPUTE_INDEX_MAGIC:
            return set()
        count = struct.unpack_from("<I", header, COMPUTE_HEADER - 4)[0]
        table = index.read(COMPUTE_ENTRY * count + 1) if count <= COMPUTE_MAX_ENTRIES else b""
    if count > COMPUTE_MAX_ENTRIES or len(table) != COMPUTE_ENTRY * count:
        return set()
    return {f"{device}-{struct.unpack_from('<Q', table, COMPUTE_ENTRY * i + 40)[0]:016x}.rec" for i in range(count)}


def driver_cache_files(root):
    found = {}
    if os.path.isdir(root):
        for directory, _, files in os.walk(root):
            for name in files:
                path = os.path.join(directory, name)
                found[os.path.relpath(path, root)] = path
    return found


def same_bytes(left, right):
    if os.path.getsize(left) != os.path.getsize(right):
        return False
    with open(left, "rb") as one, open(right, "rb") as other:
        for block in iter(lambda: one.read(1024 * 1024), b""):
            if other.read(len(block)) != block:
                return False
    return True


def same_driver_cache(left, right):
    return left.keys() == right.keys() and all(same_bytes(left[name], right[name]) for name in left)


def link_binary(source, target):
    link_fallback = (errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP, errno.EINVAL)
    try:
        os.link(source, target)
        return "linked"
    except FileExistsError:
        return "present"
    except FileNotFoundError:
        return "gone"
    except OSError as error:
        if error.errno not in link_fallback:
            raise
    tmp = target + f".{os.getpid()}.seed.tmp"
    try:
        shutil.copyfile(source, tmp)
        try:
            os.link(tmp, target)
            return "copied"
        except FileExistsError:
            return "present"
        except OSError as error:
            if error.errno not in link_fallback:
                raise
        if os.path.exists(target):
            return "present"
        os.replace(tmp, target)
        return "copied"
    except FileNotFoundError:
        return "gone"
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)


def xxh3():
    path = os.environ.get("ANYPS5_XXHASH_DLL") or ctypes.util.find_library("xxhash")
    if not path and os.name == "nt":
        raise OSError("xxhash.dll was not found: set ANYPS5_XXHASH_DLL to <build>/precache-tool/xxhash.dll")
    lib = ctypes.CDLL(path or "libxxhash.so.0")
    digest = lib.XXH3_64bits
    digest.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    digest.restype = ctypes.c_uint64
    return digest


def zstd_decompress():
    if os.name == "nt":
        try:
            from compression import zstd
        except ImportError:
            zstd = None
        if zstd is not None:
            def decompress_python(payload, raw_size):
                try:
                    raw = zstd.decompress(payload)
                except zstd.ZstdError:
                    return b""
                return raw if len(raw) <= raw_size else b""

            return decompress_python
    lib = ctypes.CDLL(ctypes.util.find_library("zstd") or "libzstd.so.1")
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint

    def decompress(payload, raw_size):
        out = ctypes.create_string_buffer(raw_size)
        got = lib.ZSTD_decompress(out, raw_size, payload, len(payload))
        if lib.ZSTD_isError(got):
            return b""
        return ctypes.string_at(out, got)

    return decompress


def follows_native_store(candidate, previous):
    with open(candidate, "rb") as new, open(previous, "rb") as old:
        for block in iter(lambda: old.read(1024 * 1024), b""):
            if new.read(len(block)) != block:
                return False
        return True


def complete_extension(path, offset):
    digest = xxh3()
    size_of_file = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(offset)
        while frame := f.read(16):
            if len(frame) != 16:
                return False
            size, raw_size, checksum = struct.unpack("<IIQ", frame)
            if not size or not raw_size or size > size_of_file - f.tell():
                return False
            payload = f.read(size)
            if len(payload) != size or digest(payload, size) != checksum:
                return False
    return True


def complete_shader_store(path):
    with open(path, "rb") as store:
        prefix = store.read(4096)
    magic = prefix.find(ZSTD_MAGIC, 24)
    return magic >= 24 and complete_extension(path, magic - 16)


def driver_signature(path):
    with open(path, "rb") as cache:
        signature = cache.readline(128)
    if (re.fullmatch(rb"KytyPC2:(?:[0-9a-f]{8}:){3}[0-9a-f]{32}(?::sets3)?\n", signature)
            and os.path.getsize(path) > len(signature) + 8):
        return signature
    return None


def store_files(title, names):
    return [name for name in names
            if re.fullmatch(re.escape(title) + r"(?:\.[0-9a-f]{16})?\.(?:shaders|linked|bin)", name)]


def cmd_signature(args):
    store = Store(args.root, args.stem, args.title)
    store.detect_stem(args.cache, store.shared)
    found = set()
    for name in sorted(os.listdir(args.cache)):
        path = os.path.join(args.cache, name)
        if re.fullmatch(re.escape(store.title) + r"(?:\.[0-9a-f]{16})?\.bin", name) and os.path.isfile(path) and not is_link(path):
            signature = driver_signature(path)
            if signature:
                found.add(signature[len(b"KytyPC2:"):].decode().strip())
    if not found:
        raise SystemExit(f"no driver cache with a device signature in {args.cache}: run the title once on this GPU first")
    for signature in sorted(found):
        print(signature)


def cmd_stamp(args):
    print(stamp_of(args.build))


def cmd_binary_dir(args):
    store = Store(args.root)
    print(store.binary_dir(resolve_stamp(args), requested_profile()))


def read_shader_order(path):
    entries = {}
    try:
        with open(path, encoding="utf-8") as stream:
            lines = stream.readlines()
    except UnicodeDecodeError as error:
        raise SystemExit(f"invalid UTF-8 in shader order file {path}: {error}") from error
    if not lines:
        raise SystemExit(f"unsupported shader order file {path}: expected {ORDER_HEADER!r}")
    header = lines[0].strip()
    if header != ORDER_HEADER:
        raise SystemExit(f"unsupported shader order file {path}: expected {ORDER_HEADER!r}")
    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 4 or not re.fullmatch(r"[0-9a-fA-F]{16}", parts[0]):
            raise SystemExit(f"invalid shader order line in {path}: {line!r}")
        digest = parts[0].lower()
        try:
            tier, entry_idx, entry_count = int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError as error:
            raise SystemExit(f"invalid integer in shader order line in {path}: {line!r}") from error
        if (tier < 0 or tier > 255 or entry_idx < 0 or entry_idx > 0xFFFFFFFF or
                entry_count < 0 or entry_count > 0xFFFFFFFF):
            raise SystemExit(f"out-of-range shader order entry in {path}: {line!r}")
        record = (tier, entry_idx, entry_count)
        previous = entries.get(digest)
        if previous is None or (tier, entry_idx) < (previous[0], previous[1]):
            entries[digest] = record
    return entries


def merge_shader_order(store, order_paths):
    if not order_paths:
        return
    with store.locked():
        merged = read_shader_order(store.order) if os.path.isfile(store.order) else {}
        for path in order_paths:
            for digest, record in read_shader_order(path).items():
                previous = merged.get(digest)
                if previous is None or (record[0], record[1]) < (previous[0], previous[1]):
                    merged[digest] = record
        os.makedirs(store.shared, exist_ok=True)
        rows = sorted(merged.items(), key=lambda item: (item[1][0], item[1][1], item[0]))
        tmp_name = None
        try:
            fd, tmp_name = tempfile.mkstemp(dir=store.shared, prefix=".order-")
            try:
                set_mode(fd, 0o644)
                stream = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
            except BaseException:
                os.close(fd)
                raise
            with stream as out:
                out.write(ORDER_HEADER + "\n")
                for digest, (tier, entry_idx, entry_count) in rows:
                    out.write(f"{digest} {tier} {entry_idx} {entry_count}\n")
            os.replace(tmp_name, store.order)
            tmp_name = None
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass


def cmd_init(args):
    store = Store(args.root, args.stem, args.title)
    if not store.stem:
        for source in args.code + args.kpm:
            name = re.sub(r"(?:\.shared)?\.(?:code|kpm)$", "", os.path.basename(source))
            if "_" in name and re.fullmatch(STEM_PATTERN, name):
                store.use_stem(name)
                break
    store.detect_stem(store.shared)
    order_paths = list(args.order or [])
    seen_order = {os.path.normcase(os.path.normpath(os.path.abspath(p))) for p in order_paths}
    for code_path in args.code:
        sibling = os.path.join(os.path.dirname(os.path.abspath(code_path)), "shader-order.txt")
        key = os.path.normcase(os.path.normpath(os.path.abspath(sibling)))
        if os.path.isfile(sibling) and key not in seen_order:
            seen_order.add(key)
            order_paths.append(sibling)
    for order_path in order_paths:
        read_shader_order(order_path)
    merge_into_shared(store, args.code, args.kpm)
    if order_paths:
        merge_shader_order(store, order_paths)


def cmd_merge(args):
    store = Store(args.root, args.stem, args.title)
    store.detect_stem(args.cache, store.shared)
    own = os.path.join(args.cache, store.stem + ".kpm")
    merge_into_shared(store, [os.path.join(args.cache, store.stem + ".code")],
                      [own] if os.path.exists(own) and not is_link(own) else [], recovering=args.recover)
    if args.build or args.stamp:
        checkpoint(store, args.cache, resolve_stamp(args), args.recover)


def cmd_refuse(args):
    store = Store(args.root, args.stem, args.title)
    word = args.hash.lower().removeprefix("0x")
    if not re.fullmatch(r"[0-9a-f]{1,16}", word):
        raise SystemExit(f"invalid shader hash {args.hash!r}")
    with store.locked():
        with open(store.refused_path, "a", encoding="utf-8") as out:
            out.write(f"{word}  # {' '.join(args.reason) or 'refused'}\n")
    try:
        store.detect_stem(store.shared)
    except SystemExit:
        print(f"[cache] {word} refused; no shared store yet, nothing to remove")
        return
    merge_into_shared(store, [], [])


def find_matching_shader_store(cache, title, stamp):
    if not os.path.isdir(cache):
        return None
    expected = struct.pack("<Q", int(stamp, 16))
    pattern = re.compile(re.escape(title) + r"(?:\.[0-9a-f]{16})?\.shaders$")
    candidates = []
    for name in os.listdir(cache):
        if not pattern.fullmatch(name):
            continue
        candidate = os.path.join(cache, name)
        if not os.path.isfile(candidate) or os.path.getsize(candidate) <= 8:
            continue
        with open(candidate, "rb") as handle:
            if handle.read(8) == expected:
                candidates.append(candidate)
    if not candidates:
        return None
    base = os.path.join(cache, title + ".shaders")
    return max(candidates, key=lambda p: (os.stat(p).st_mtime_ns, p == base, os.path.getsize(p)))


def shader_store_paths(directory, title):
    if not os.path.isdir(directory):
        return []
    pattern = re.compile(re.escape(title) + r"(?:\.[0-9a-f]{16})?\.shaders$")
    return sorted(
        os.path.join(directory, name)
        for name in os.listdir(directory)
        if pattern.fullmatch(name) and os.path.isfile(os.path.join(directory, name))
    )


def checkpoint(store, cache, stamp, recovering):
    profile = session_profile(cache)
    target = store.binary_dir(stamp, profile)
    native = find_matching_shader_store(cache, store.title, stamp)
    if native is None:
        return
    saved = []
    with store.locked():
        os.makedirs(target, exist_ok=True)
        previous = os.path.join(target, os.path.basename(native))
        if os.path.isfile(previous):
            size = os.path.getsize(previous)
            save_store = os.path.getsize(native) > size and follows_native_store(native, previous)
            if save_store and (recovering or profile == "emulated"):
                save_store = complete_extension(native, size)
        else:
            save_store = complete_shader_store(native) if profile == "emulated" else not recovering
        if save_store:
            copy_file(native, previous)
            saved.append(os.path.basename(previous))
        for name in os.listdir(cache):
            if not re.fullmatch(re.escape(store.title) + r"(?:\.[0-9a-f]{16})?\.bin", name):
                continue
            candidate = os.path.join(cache, name)
            if not os.path.isfile(candidate):
                continue
            signature = driver_signature(candidate)
            if signature is None:
                continue
            previous = os.path.join(target, name)
            if os.path.isfile(previous) and (
                    os.path.getsize(candidate) <= os.path.getsize(previous)
                    or driver_signature(previous) != signature):
                continue
            copy_file(candidate, previous)
            saved.append(name)
    if saved:
        print(f"[cache] {target}: progress kept in {', '.join(sorted(saved))}")


def cmd_checkpoint(args):
    store = Store(args.root, args.stem, args.title)
    store.detect_stem(args.cache, store.shared)
    checkpoint(store, args.cache, resolve_stamp(args), args.recover)


def cmd_prepare(args):
    store = Store(args.root, args.stem, args.title)
    store.detect_stem(args.cache if os.path.isdir(args.cache) else None, store.shared)
    if is_link(args.cache):
        raise SystemExit(f"{args.cache} is a link: give a real folder, the game writes into it")
    if not os.path.exists(store.code):
        raise SystemExit(f"{store.code} is missing: run init or merge first")
    os.makedirs(args.cache, exist_ok=True)
    stamp = resolve_stamp(args)
    profile = requested_profile()
    binary = store.binary_dir(stamp, profile)
    with store.locked():
        code = os.path.join(args.cache, store.stem + ".code")
        if not os.path.exists(code):
            copy_file(store.code, code)
        if os.path.isfile(store.order):
            order_dest = os.path.join(args.cache, store.stem + ".order")
            with open(store.order, "rb") as src_stream:
                src_bytes = src_stream.read()
            if os.path.isfile(order_dest):
                with open(order_dest, "rb") as dst_stream:
                    dst_bytes = dst_stream.read()
            else:
                dst_bytes = None
            if dst_bytes != src_bytes:
                copy_file(store.order, order_dest)
        os.makedirs(store.shared, exist_ok=True)
        if not os.path.exists(store.kpm):
            write_kpm(store.kpm, {}, [], {})
        manifest_state = link_manifest(store.kpm, os.path.join(args.cache, store.stem + ".shared.kpm"))
        own = os.path.join(args.cache, store.stem + ".kpm")
        if not os.path.exists(own):
            with open(own, "w", encoding="utf-8") as out:
                out.write(HEADER + "\n")
        copied = []
        src = os.path.join(store.by_stamp, stamp)
        if os.path.isdir(src):
            names = set(os.listdir(binary)) if os.path.isdir(binary) else set()
            names.update(name for name in os.listdir(src) if name.endswith(".bin"))
            for name in sorted(store_files(store.title, names)):
                source = os.path.join(binary, name)
                if not os.path.isfile(source):
                    source = os.path.join(src, name)
                if os.path.isfile(source):
                    copy_file(source, os.path.join(args.cache, name))
                    copied.append(name)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.cache, delete=False) as out:
            out.write(profile + "\n")
        os.replace(out.name, os.path.join(args.cache, ".rt-profile"))
        link_compute_binaries(store, args.cache)
        reused = len(binary_names(store.compute_binaries))
    if copied:
        state = f"precooked: {', '.join(sorted(copied))}"
    elif reused:
        state = (f"nothing precooked for this stamp (by-stamp/{stamp} absent): every module translates again, and the "
                 f"{reused} driver binaries of compute-binaries serve each pipeline whose input did not change")
    else:
        state = (f"nothing precooked for this stamp (by-stamp/{stamp} absent) and compute-binaries is empty: the driver "
                 f"compiles every pipeline; seed --from <earlier store> starts from the binaries of another store")
    print(f"[cache] {args.cache}: stamp {stamp}, RT profile {profile}, shared .code copied, shared manifest {manifest_state}, {state}")


def cmd_import_stamp(args):
    store = Store(args.root, args.stem, args.title)
    store.detect_stem(args.cache, store.shared)
    stamp = resolve_stamp(args)
    destination = store.binary_dir(stamp, session_profile(args.cache))
    with store.locked():
        os.makedirs(destination, exist_ok=True)
        for name in store_files(store.title, os.listdir(args.cache)):
            path = os.path.join(args.cache, name)
            if os.path.isfile(path):
                copy_file(path, os.path.join(destination, name))
                print(f"[cache] {destination}/{name}: {os.path.getsize(path) / 1e6:.1f} MB")
        link = os.path.join(args.cache, store.compute_link)
        already_linked = is_link(link) and os.path.realpath(link) == os.path.realpath(store.compute_binaries)
        moved = link_compute_binaries(store, args.cache)
        if already_linked:
            print(f"[cache] {store.compute_binaries}: already linked from {link} (nothing to import)")
        else:
            print(f"[cache] {store.compute_binaries}: {moved} compute binaries imported, {link} points there")


def cmd_seed(args):
    store = Store(args.root)
    source = Store(args.source)
    if os.path.realpath(store.root) == os.path.realpath(source.root):
        raise SystemExit("seed: the source is this store")
    names = binary_names(source.compute_binaries) | binary_names(source.compute_binaries, COMPUTE_RECORD)
    source_cache = driver_cache_files(os.path.join(source.root, "nvcache"))
    if not names and not source_cache:
        raise SystemExit(f"seed: {source.root} has no compute-binaries and no nvcache")
    target_cache_root = os.path.join(store.root, "nvcache")
    os.makedirs(store.shared, exist_ok=True)
    with contextlib.ExitStack() as locks:
        try:
            locks.enter_context(file_lock(store.gc_lock_path, wait=False))
        except BlockingIOError as error:
            raise SystemExit("seed: a gc holds the binary lock of this store") from error
        locks.enter_context(store.locked())
        target_cache = driver_cache_files(target_cache_root)
        if target_cache and source_cache and not same_driver_cache(source_cache, target_cache):
            raise SystemExit(f"seed: {target_cache_root} already holds another driver cache, and the binaries of "
                             f"{source.root} embed objects of its own; move it aside or seed an empty store")
        if source_cache and not target_cache:
            if os.path.isdir(target_cache_root):
                shutil.rmtree(target_cache_root)
            staging = tempfile.mkdtemp(dir=store.root, prefix=".nvcache-")
            try:
                shutil.copytree(os.path.join(source.root, "nvcache"), os.path.join(staging, "nvcache"), symlinks=True)
                os.rename(os.path.join(staging, "nvcache"), target_cache_root)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            cache_state = f"driver cache copied ({len(source_cache)} files)"
        else:
            cache_state = "driver cache already the same" if source_cache else "no driver cache in the source"
        os.makedirs(store.compute_binaries, exist_ok=True)
        counts = {"linked": 0, "copied": 0, "present": 0, "gone": 0}
        for name in sorted(names, key=lambda name: (name.endswith(".bin"), name)):
            counts[link_binary(os.path.join(source.compute_binaries, name), os.path.join(store.compute_binaries, name))] += 1
    print(f"[seed] {store.root} from {source.root}: {counts['linked']} binaries linked, {counts['copied']} copied, "
          f"{counts['present']} already here, {counts['gone']} removed from the source meanwhile; {cache_state}")


def store_frames_at(store_file, digest):
    end = os.fstat(store_file.fileno()).st_size
    store_file.seek(0)
    prefix = store_file.read(4096)
    start = 8
    while True:
        magic = prefix.find(ZSTD_MAGIC, start + 16)
        if magic < 0:
            return None, []
        offset = magic - 16
        size, raw_size, checksum = STORE_FRAME.unpack_from(prefix, offset)
        if size and raw_size and size <= end - magic:
            store_file.seek(magic)
            if digest(store_file.read(size), size) == checksum:
                break
        start = offset + 1
    header_size, frames = offset, []
    while offset + STORE_FRAME.size <= end:
        store_file.seek(offset)
        size, raw_size, checksum = STORE_FRAME.unpack(store_file.read(STORE_FRAME.size))
        if not size or not raw_size or size > end - offset - STORE_FRAME.size:
            break
        payload = store_file.read(size)
        if digest(payload, size) != checksum:
            break
        frames.append((offset, size, raw_size))
        offset += STORE_FRAME.size + size
    return header_size, frames


def frame_raw(store_file, frame, decompress):
    store_file.seek(frame[0] + STORE_FRAME.size)
    return decompress(store_file.read(frame[1]), frame[2])


def module_identity(raw):
    if len(raw) < 21 or raw[0] not in (STORE_RECORD_MODULE, STORE_RECORD_TABLE):
        return None
    hash_ = struct.unpack_from("<Q", raw, 5)[0]
    count = struct.unpack_from("<I", raw, 17)[0]
    at = 21 + 4 * count
    if raw[0] == STORE_RECORD_TABLE:
        at += 4
    else:
        if len(raw) < at + 4:
            return hash_, None
        at += 4 + struct.unpack_from("<I", raw, at)[0]
    return hash_, struct.unpack_from("<Q", raw, at)[0] if len(raw) >= at + 8 else None


def drop_from_store(path, hashes):
    digest = xxh3()
    decompress = zstd_decompress()
    with open(path, "rb") as handle:
        header_size, frames = store_frames_at(handle, digest)
        if header_size is None:
            return None
        end = os.fstat(handle.fileno()).st_size
        drop, module_ids = set(), set()
        for index, frame in enumerate(frames):
            identity = module_identity(frame_raw(handle, frame, decompress))
            if identity and identity[0] in hashes:
                drop.add(index)
                if identity[1] is not None:
                    module_ids.update((identity[1], identity[1] ^ PLAIN_MODULE_ID_XOR))
        pipelines = 0
        if module_ids:
            for index, frame in enumerate(frames):
                if index in drop:
                    continue
                raw = frame_raw(handle, frame, decompress)[:33]
                if len(raw) == 33 and raw[0] in (STORE_RECORD_PIPELINE, STORE_RECORD_NATIVE):
                    if set(struct.unpack_from("<4Q", raw, 1)) & module_ids:
                        drop.add(index)
                        pipelines += 1
        tail = end - (frames[-1][0] + STORE_FRAME.size + frames[-1][1] if frames else header_size)
        if not drop:
            return len(frames), 0, 0, tail
        handle.seek(0)
        header = handle.read(header_size)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), prefix=".shaders-")
        try:
            set_mode(fd, os.stat(path).st_mode & 0o777)
            with os.fdopen(fd, "wb") as out:
                out.write(header)
                for index, (offset, size, _) in enumerate(frames):
                    if index not in drop:
                        handle.seek(offset)
                        out.write(handle.read(STORE_FRAME.size + size))
                out.flush()
                os.fsync(out.fileno())
            handle.close()
            os.replace(tmp, path)
            with contextlib.suppress(OSError):
                os.remove(path + ".idx")
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(tmp)
            raise
    return len(frames), len(drop) - pipelines, pipelines, tail


def drop_from_manifest(path, hashes):
    if not os.path.isfile(path) or is_link(path):
        return None
    layouts = {}
    modules, pipelines = read_kpm(path, layouts)
    kept, kept_pipelines, dm, _ = filter_kpm(modules, pipelines, hashes)
    if dm or len(kept_pipelines) != len(pipelines):
        write_kpm(path, kept, kept_pipelines, layouts)
    return dm, len(pipelines) - len(kept_pipelines)


def cmd_drop(args):
    store = Store(args.root, args.stem, args.title)
    store.detect_stem(store.shared, *args.cache)
    hashes = {int(h.lower().removeprefix("0x"), 16) for h in args.hash}
    names = ", ".join(f"{h:016x}" for h in sorted(hashes))
    manifests = [store.kpm] + args.kpm
    stores = list(args.store)
    if args.stamp:
        for profile in ("default", "emulated"):
            directory = store.binary_dir(args.stamp, profile)
            matched = shader_store_paths(directory, store.title)
            stores.extend(matched if matched else [os.path.join(directory, store.title + ".shaders")])
    for cache in args.cache:
        matched = shader_store_paths(cache, store.title)
        stores.extend(matched if matched else [os.path.join(cache, store.title + ".shaders")])
    with store.locked():
        for path in dict.fromkeys(os.path.abspath(p) for p in manifests):
            result = drop_from_manifest(path, hashes)
            if result is not None:
                print(f"[drop] {names}: {path}: {result[0]} modules, {result[1]} pipelines removed")
        for path in dict.fromkeys(os.path.abspath(p) for p in stores):
            if not os.path.isfile(path):
                continue
            result = drop_from_store(path, hashes)
            if result is None:
                print(f"[drop] {path}: no readable record, left as is")
                continue
            frames, modules, pipelines, tail = result
            print(f"[drop] {names}: {path}: {modules} modules and {pipelines} pipelines removed out of {frames} records"
                  + (f", {tail} bytes of incomplete tail removed" if tail and modules + pipelines else ""))


def manifest_digest(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def binary_index_from_log(path):
    device, count, names = None, 0, set()
    with open(path, encoding="utf-8", errors="replace") as log:
        for line in log:
            header = re.fullmatch(r"kyty_precache: compute binary index ([0-9a-f]{16}) ([0-9]+)\n", line)
            if header:
                if device is not None:
                    raise ValueError(f"binary index repeated in {path}")
                device, count = header[1], int(header[2])
            if line.startswith("kyty_precache: compute binary key "):
                name = line.rsplit(maxsplit=1)[-1]
                if not COMPUTE_BINARY.fullmatch(name) or not name.startswith(f"{device}-") or name in names:
                    raise ValueError(f"invalid binary key in {path}")
                names.add(name)
    if device is None or count != len(names):
        raise ValueError(f"incomplete binary index in {path}")
    return device, names


def cmd_index_binaries(args):
    store = Store(args.root, args.stem, args.title)
    store.detect_stem(store.shared)
    with store.locked():
        profile = requested_profile()
        target = args.output or os.path.join(store.binary_dir(args.stamp, profile), BINARY_INDEX)
        digest = manifest_digest(args.manifest)
        if manifest_digest(store.kpm) != digest:
            print("[cache] index ignored: the shared manifest changed", file=sys.stderr)
            return 1
        names, devices = set(), set()
        try:
            for log in args.logs:
                device, keys = binary_index_from_log(log)
                devices.add(device)
                names.update(keys)
            if len(devices) != 1:
                raise ValueError("the index needs one device for all passes")
        except ValueError as exc:
            print(f"[cache] index ignored: {exc}", file=sys.stderr)
            return 1
        device = devices.pop()
        directory = os.path.dirname(os.path.abspath(target))
        os.makedirs(directory, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            temporary = os.path.join(staging, BINARY_INDEX)
            with open(temporary, "w", encoding="ascii") as staged:
                staged.write(f"{args.stamp} {digest} {profile} {device} {len(names)}\n")
                staged.writelines(f"{name}\n" for name in sorted(names))
            os.replace(temporary, target)
    print(f"[cache] {len(names)} binary keys referenced for {args.stamp}, device {device}")
    return 0


def read_binary_index(path, stamp, digest, profile):
    with open(path, encoding="ascii") as index:
        fields = index.readline().split()
        names = index.read().splitlines()
    unique = set(names)
    if (len(fields) != 5 or fields[:3] != [stamp, digest, profile]
            or not re.fullmatch(r"[0-9a-f]{16}", fields[3]) or fields[4] != str(len(names))
            or len(names) != len(unique)
            or any(not COMPUTE_BINARY.fullmatch(name) or not name.startswith(fields[3] + "-") for name in names)):
        raise ValueError(f"invalid or stale binary index: {path}")
    return fields[3], unique


def cmd_gc(args):
    store = Store(args.root, args.stem, args.title)
    store.detect_stem(store.shared)
    targets = [(args.stamp, args.index), *args.also_index]
    stamps = ", ".join(stamp for stamp, _ in targets)
    requested = requested_profile()
    os.makedirs(store.shared, exist_ok=True)
    with contextlib.ExitStack() as locks:
        try:
            locks.enter_context(file_lock(store.gc_lock_path, exclusive=not args.dry_run, wait=False))
        except BlockingIOError as error:
            raise SystemExit("[gc] another precook or gc holds the binary lock") from error
        locks.enter_context(store.locked())
        live, devices = set(), set()
        try:
            digest = manifest_digest(store.kpm)
            for stamp, override in targets:
                store.binary_dir(stamp, requested)
                for profile in ("default", "emulated"):
                    directory = store.binary_dir(stamp, profile)
                    if profile != requested and not shader_store_paths(directory, store.title):
                        continue
                    index = override if profile == requested and override else os.path.join(directory, BINARY_INDEX)
                    device, names = read_binary_index(index, stamp, digest, profile)
                    devices.add(device)
                    live.update(names)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"[gc] no binary removed: {exc}") from exc
        candidates, records, shared = [], [], set()
        retained, other = 0, 0
        entries = os.scandir(store.compute_binaries) if os.path.isdir(store.compute_binaries) else []
        with contextlib.ExitStack() as scan:
            if entries:
                scan.enter_context(entries)
            for entry in entries:
                record = COMPUTE_RECORD.fullmatch(entry.name)
                if not (record or COMPUTE_BINARY.fullmatch(entry.name)) or not entry.is_file(follow_symlinks=False):
                    continue
                if entry.name.split("-", 1)[0] not in devices:
                    other += 1
                elif record:
                    records.append((entry.name, entry.path, entry.stat(follow_symlinks=False).st_size))
                elif entry.name in live:
                    retained += 1
                    try:
                        shared.update(shared_record_names(entry.path))
                    except OSError as exc:
                        raise SystemExit(f"[gc] no binary removed: {exc}") from exc
                else:
                    candidates.append((entry.path, entry.stat(follow_symlinks=False).st_size))
        unused = [(path, size) for name, path, size in records if name not in shared]
        candidates += unused
        print(f"[gc] {stamps}: {retained} referenced, {len(records) - len(unused)} shared records kept, "
              f"{other} for other devices, {len(candidates)} to remove, {sum(size for _, size in candidates)} bytes", flush=True)
        if not args.dry_run:
            for path, _ in candidates:
                os.unlink(path)
            print(f"[gc] {len(candidates)} removed, {sum(size for _, size in candidates)} bytes")


def write_replacing(path, data):
    tmp = path + f".{os.getpid()}.share.tmp"
    try:
        with open(tmp, "wb") as out:
            out.write(data)
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)


def holds(path, data):
    try:
        with open(path, "rb") as existing:
            return existing.read(len(data) + 1) == data
    except FileNotFoundError:
        return False


def share_binary(path, digest):
    with open(path, "rb") as source:
        data = source.read()
    if len(data) < COMPUTE_HEADER or data[:len(COMPUTE_INLINE_MAGIC)] != COMPUTE_INLINE_MAGIC:
        return None
    count = struct.unpack_from("<I", data, COMPUTE_HEADER - 4)[0]
    table = COMPUTE_HEADER + COMPUTE_ENTRY * count
    if count > COMPUTE_MAX_ENTRIES or len(data) < table:
        return None
    blobs, offset = [], table
    for i in range(count):
        size, checksum = struct.unpack_from("<IQ", data, COMPUTE_HEADER + COMPUTE_ENTRY * i + 36)
        blob = data[offset:offset + size]
        if size == 0 or len(blob) != size or digest(blob, size) != checksum:
            return None
        blobs.append((checksum, blob))
        offset += size
    if offset != len(data):
        return None
    folder, device = os.path.dirname(path), os.path.basename(path).split("-", 1)[0]
    for checksum, blob in blobs:
        record = os.path.join(folder, f"{device}-{checksum:016x}.rec")
        if not holds(record, blob):
            write_replacing(record, blob)
    write_replacing(path, COMPUTE_INDEX_MAGIC + data[len(COMPUTE_INDEX_MAGIC):table])
    return len(data) - table


def cmd_share_binaries(args):
    store = Store(args.root)
    os.makedirs(store.shared, exist_ok=True)
    with contextlib.ExitStack() as locks:
        try:
            locks.enter_context(file_lock(store.gc_lock_path, wait=False))
        except BlockingIOError as error:
            raise SystemExit("[share] another precook or gc holds the binary lock") from error
        locks.enter_context(store.locked())
        digest = xxh3()
        shared, skipped, moved = 0, 0, 0
        for name in sorted(binary_names(store.compute_binaries)):
            result = share_binary(os.path.join(store.compute_binaries, name), digest)
            if result is None:
                skipped += 1
            else:
                shared += 1
                moved += result
        records = binary_names(store.compute_binaries, COMPUTE_RECORD)
        size = sum(os.path.getsize(os.path.join(store.compute_binaries, name)) for name in records)
    print(f"[share] {shared} binaries now share their records, {skipped} left as they were; "
          f"{moved} bytes moved out into {len(records)} records of {size} bytes")


def cmd_status(args):
    store = Store(args.root, args.stem, args.title)
    store.detect_stem(store.shared)
    records = read_code(store.code)
    layouts = {}
    modules, pipelines = read_kpm(store.kpm, layouts)
    print(f"shared: {len(records)} shaders, {len(modules)} modules, {len(pipelines)} pipelines, "
          f"{len(layouts)} tessellation layouts, refused {len(store.refused())}")
    if os.path.isdir(store.compute_binaries):
        names = [name for name in os.listdir(store.compute_binaries)
                 if COMPUTE_BINARY.fullmatch(name) or COMPUTE_RECORD.fullmatch(name)]
        size = sum(os.path.getsize(os.path.join(store.compute_binaries, name)) for name in names)
        records = sum(1 for name in names if name.endswith(".rec"))
        print(f"compute-binaries: {len(names) - records} compute binaries, {records} shared records, {size / 1e6:.1f} MB")
    if os.path.isdir(store.by_stamp):
        for stamp in sorted(os.listdir(store.by_stamp)):
            for directory, _, files in sorted(os.walk(os.path.join(store.by_stamp, stamp))):
                print(f"{os.path.relpath(directory, store.root)}: " + ", ".join(
                    f"{f} {os.path.getsize(os.path.join(directory, f)) / 1e6:.1f} MB" for f in sorted(files)))


def cmd_driver_cache_env(args):
    root = os.path.abspath(args.root)
    values = {
        "__GL_SHADER_DISK_CACHE": "1",
        "__GL_SHADER_DISK_CACHE_PATH": os.path.join(root, "nvcache"),
        "__GL_SHADER_DISK_CACHE_APP_NAME": args.app_name,
        "__GL_SHADER_DISK_CACHE_SKIP_CLEANUP": "1",
        "__GL_SHADER_DISK_CACHE_SIZE": str(args.size_gib * 1024 ** 3),
    }
    print("unset DISPLAY XAUTHORITY")
    for key, value in values.items():
        print(f"export {key}={shlex.quote(value)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generic store for precooked shader data: stamp, shared manifest, by-stamp store, crash recovery")
    parser.add_argument("--root", default=os.environ.get("PRECOOK_CACHE_ROOT") or "precook-cache",
                        help="store folder (default: $PRECOOK_CACHE_ROOT, else ./precook-cache)")
    parser.add_argument("--stem", default=os.environ.get("PRECOOK_STEM"),
                        help="<title id>_<APP_VER> of the title's param.sfo, read from the single .code store when omitted")
    parser.add_argument("--title", default=os.environ.get("PRECOOK_TITLE"),
                        help="title id when it is not what comes before the last underscore of the stem")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add(name, func, *, cache=False, stamped=False):
        p = sub.add_parser(name)
        if cache:
            p.add_argument("cache", help="a _PipelineCache folder")
        if stamped:
            p.add_argument("--build", help="build folder holding core/kyty/generated/kytyShaderStoreStamp.h")
            p.add_argument("--stamp", help="stamp, 0x followed by 16 hex digits")
        p.set_defaults(func=func)
        return p

    p = add("stamp", cmd_stamp)
    p.add_argument("build")
    p = add("binary-dir", cmd_binary_dir)
    p.add_argument("--stamp", required=True)
    p = add("init", cmd_init)
    p.add_argument("--code", action="append", default=[])
    p.add_argument("--kpm", action="append", default=[])
    p.add_argument("--order", action="append", default=[])
    p = add("merge", cmd_merge, cache=True, stamped=True)
    p.add_argument("--recover", action="store_true", help="after a crash: ignore a manifest line the game did not finish writing and keep only complete store growth")
    p = add("checkpoint", cmd_checkpoint, cache=True, stamped=True)
    p.add_argument("--recover", action="store_true")
    add("prepare", cmd_prepare, cache=True, stamped=True)
    add("import-stamp", cmd_import_stamp, cache=True, stamped=True)
    p = add("seed", cmd_seed)
    p.add_argument("--from", dest="source", required=True,
                   help="an earlier store of the same title: its driver binaries and driver cache start this one")
    add("signature", cmd_signature, cache=True)
    p = add("refuse", cmd_refuse)
    p.add_argument("hash")
    p.add_argument("reason", nargs="*")
    p = add("drop", cmd_drop)
    p.add_argument("hash", nargs="+")
    p.add_argument("--stamp")
    p.add_argument("--cache", action="append", default=[])
    p.add_argument("--store", action="append", default=[])
    p.add_argument("--kpm", action="append", default=[])
    p = add("index-binaries", cmd_index_binaries)
    p.add_argument("--stamp", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output")
    p.add_argument("logs", nargs="+")
    p = add("gc", cmd_gc)
    p.add_argument("--stamp", required=True)
    p.add_argument("--index")
    p.add_argument("--also-index", nargs=2, action="append", default=[], metavar=("STAMP", "INDEX"))
    p.add_argument("--dry-run", action="store_true")
    add("share-binaries", cmd_share_binaries)
    add("status", cmd_status)
    p = add("driver-cache-env", cmd_driver_cache_env)
    p.add_argument("--app-name", default="precook")
    p.add_argument("--size-gib", type=int, default=16)

    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
