import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile


def footer():
    trailer = bytearray(48)
    trailer[:8] = b'barefoot'
    struct.pack_into('<4I', trailer, 16, 1, 16, 0, 0)
    return trailer


def create_compute_shader(code=(0xBF810000, 0, 0, 0), user_sgprs=0, stage=0):
    registers = [(0x207, 8), (0x208, 4), (0x209, 1), (0x212, 0), (0x213, user_sgprs << 1), (0x20C, 0), (0x20D, 0)]
    if stage:
        registers = []
    header = bytearray(96 + len(registers) * 8 + 20)
    struct.pack_into('<2I', header, 0, 0x34333231, 24)
    struct.pack_into('<2q', header, 32, 96 - 32, 96 + len(registers) * 8 - 40)
    struct.pack_into('<2I', header, 64, len(header), 4 * len(code) + len(footer()))
    header[90] = stage
    header[92] = len(registers)
    for index, register in enumerate(registers):
        struct.pack_into('<2I', header, 96 + index * 8, *register)
    trailer = footer()
    struct.pack_into('<I', trailer, 20, 4 * len(code))
    return bytes(header + struct.pack(f'<{len(code)}I', *code) + trailer)


def create_archive(shader):
    extra = len(shader) - 15
    compressed = b'\xf0' + b'\xff' * (extra // 255) + bytes([extra % 255]) + shader
    return (struct.pack('<5I', 2, 0, 0, 0, 1) + struct.pack('<QIIB', 0, len(compressed), len(shader), 0)
            + struct.pack('<2I', 0, 0) + compressed)


def create_pak(name, payload):
    name = name.encode() + b'\0'
    entry = struct.pack('<3QI', 0, len(payload), len(payload), 0) + bytes(20) + struct.pack('<BI', 0, 0)
    stored = entry + payload
    index = struct.pack('<I', 1) + b'\0' + struct.pack('<2I', 1, len(name)) + name + entry
    trailer = struct.pack('<2I2Q', 0x5A6F12E1, 3, len(stored), len(index)) + bytes(20)
    return stored + index + trailer


def run(binary, source):
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        assets = work / 'assets'
        assets.mkdir()
        output = work / 'inventory'
        shader = create_compute_shader()
        (assets / 'pack.ushaderbytecode').write_bytes(create_archive(shader))
        (assets / 'duplicate.bin').write_bytes(shader[-64:])
        (assets / 'untyped.bin').write_bytes(struct.pack('<4I', 0xBF810000, 1, 0, 0) + footer())
        (assets / 'unreadable.ushaderbytecode').write_bytes(struct.pack('<I', 1))
        kpm = b'# kyty pipeline manifest v1\n'
        (assets / 'loose.kpm').write_bytes(kpm + b'M a cs code=0123456789abcdef t=8,4,1\n')
        (assets / 'recipes.pak').write_bytes(create_pak('packed.kpm', kpm + b'M a cs code=1234567890abcdef t=4,8,1\n'))
        (assets / 'invalid.kpm').write_bytes(b'other format\n')
        (assets / 'cache.upipelinecache').touch()
        wrapper = source / 'tools/precache/precache'
        image = work / 'image.bin'
        detached_code = struct.pack('<4I', 0xBF810000, 2, 0, 0)
        executable_header = shader[:-64] + bytes(64)
        image.write_bytes(executable_header + detached_code + footer())
        bindings = work / 'bindings.map'
        bindings.write_text(f'0 {len(executable_header)}\n')
        subprocess.run([sys.executable, wrapper, '--binary', binary, 'inventory', assets, output,
                        '--bindings', image, bindings], check=True)
        counts = json.loads((output / 'report.json').read_text())
        assert counts['shader_programs'] == 3, counts
        assert counts['creation_records'] == 1, counts
        assert counts['unresolved_containers'] == 1, counts
        assert counts['packaged_manifests'] == 2, counts
        assert counts['invalid_manifests'] == 1, counts
        assert counts['foreign_pipeline_caches'] == 1, counts
        assert counts['skipped_packaged_records'] == 0, counts
        marker, *shipped = (output / 'shipped.kpm').read_text().splitlines()
        assert marker == '# kyty pipeline manifest v1'
        assert {line.split()[3] for line in shipped} == {'code=0123456789abcdef', 'code=1234567890abcdef'}, shipped
        assert (output / 'creation-records.bin').read_bytes() == shader
        store = output / 'shaders.code'
        assert store.read_bytes().startswith(struct.pack('<Q', 0x3145444F4359544B))
        recipes = output / 'compute-recipes.txt'
        marker, *compute = recipes.read_text().splitlines()
        assert marker == 'kyty compute recipes 1' and len(compute) == 2
        digests = {recipe.split()[0] for recipe in compute}
        assert len(digests) == 2
        for recipe in compute:
            digest, *fields = recipe.split()
            assert fields == ['8', '4', '1', '0', '0', '0', '0'], recipe
            arguments = struct.pack('<Q8I', int(digest, 16), *map(int, fields), 4)
            for code in (shader[-64:-48], detached_code):
                prep = subprocess.run([binary, '--prepare-compute'], input=arguments + code, cwd=work)
                if prep.returncode == 0:
                    break
                assert prep.returncode == 64
            else:
                raise AssertionError(f'No known payload matched recipe {digest}')
            assert 'cs code=' + digest in (work / 'compute.kpm').read_text()
            assert (work / 'compute-0.spv').read_bytes().startswith(struct.pack('<I', 0x07230203))
        failed = subprocess.run([binary, '--inventory', assets, output], capture_output=True)
        assert failed.returncode != 0
        assert (output / 'creation-records.bin').read_bytes() == shader
        program_recipes(binary, wrapper, work, assets, shader)
        parallel_ranges(binary, wrapper, work, shader)
        call_recipes(binary, wrapper, work)


CODE_END = 0xBF9F0000
CALLER = (0xBE8E0308, 0xBE8F0309, 0xBE8E210E, 0xBE8E030A, 0xBE8F030B, 0xBE8E210E, 0xBF810000, CODE_END)
LEAVES = ((0x4A020285, 0xBEFD210E, CODE_END, CODE_END), (0x4A020301, 0x4A020287, 0xBE80200E, CODE_END),
          (0x4A020289, 0xBE802006, CODE_END, CODE_END))


def prepare_calls(binary, wrapper, assets, output):
    subprocess.run([sys.executable, wrapper, '--binary', binary, 'inventory', assets, output, '--program-recipes'],
                   check=True)
    marker, *rows = (output / 'compute-recipes.txt').read_text().splitlines()
    assert marker == 'kyty compute recipes 2' and len(rows) == 1, rows
    prepared = subprocess.run([sys.executable, wrapper, '--binary', binary, 'prepare', output / 'shaders.code',
                               output / 'compute-recipes.txt'], capture_output=True, text=True)
    lines = prepared.stdout.splitlines()
    assert lines, prepared.stderr
    return rows[0].split()[0], prepared, lines, Path(lines[0])


def call_recipes(binary, wrapper, work):
    alone = work / 'caller-alone'
    alone.mkdir()
    caller = create_compute_shader(CALLER, user_sgprs=12)
    (alone / 'caller.bin').write_bytes(caller)
    digest, prepared, lines, root = prepare_calls(binary, wrapper, alone, work / 'caller-alone-inventory')
    try:
        assert prepared.returncode == 1 and lines[-1] == '0 modules, recipe status {65: 1}', prepared.stdout + prepared.stderr
        assert 'Compute recipe refused: calls:user-data-target' in (root / f'{digest}-0' / 'translate.log').read_text()
        assert not (root / 'functions.bin').exists()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    linked = work / 'caller-leaves'
    linked.mkdir()
    (linked / 'caller.bin').write_bytes(caller + b''.join(create_compute_shader(leaf, stage=8) for leaf in LEAVES))
    digest, prepared, lines, root = prepare_calls(binary, wrapper, linked, work / 'caller-leaves-inventory')
    try:
        assert prepared.returncode == 0, prepared.stdout + prepared.stderr
        assert (root / 'results.tsv').read_text().splitlines() == [f'{digest}\t0\t0']
        assert len((root / 'functions.bin').read_bytes()) == sum(4 + 4 * len(leaf) for leaf in LEAVES)
        marker, *modules = (root / '_PipelineCache' / 'shaders.compute.kpm').read_text().splitlines()
        assert all(f' cs code={digest} ' in module and ' fn=' in module for module in modules), modules
        codes = {module.split(' fn=')[1].split()[0] for module in modules}
        words = [''.join(f'{word:08x}' for word in leaf[:end]) for leaf, end in zip(LEAVES, (2, 3))]
        assert codes == {first + second for first in words for second in words}, codes
        assert lines[-1] == f'{len(modules)} modules, recipe status {{0: 1}}', lines
    finally:
        shutil.rmtree(root, ignore_errors=True)


def parallel_ranges(binary, wrapper, work, shader):
    piece = 64 << 20
    split = 2 << 30
    assets = work / 'ranges'
    assets.mkdir()

    def variant(number):
        body = bytearray(shader)
        body[-60:-56] = struct.pack('<I', number)
        return bytes(body)

    placed = {split - 40: variant(1), piece - 40: variant(2), 1 << 30: variant(3), split + piece + (5 << 20): variant(4)}
    with (assets / 'wide.bin').open('wb') as stream:
        for offset, body in sorted(placed.items()):
            stream.seek(offset)
            stream.write(body)
        stream.truncate(split + 3 * piece)
    (assets / 'small.bin').write_bytes(variant(5) + variant(6))
    outputs = []
    for jobs in (1, 4):
        output = work / f'ranges-{jobs}'
        subprocess.run([sys.executable, wrapper, '--binary', binary, 'inventory', assets, output, '--jobs', str(jobs)], check=True)
        outputs.append(output)
    counts = json.loads((outputs[0] / 'report.json').read_text())
    assert counts['shader_programs'] == 6 and counts['creation_records'] == 6, counts
    assert counts['files_read'] == 2 and counts['raw_files'] == 2, counts
    assert counts['bytes_read'] == split + 3 * piece + len(variant(1)) * 2, counts
    for name in ('shaders.code', 'creation-records.bin', 'shipped.kpm', 'report.json'):
        assert (outputs[0] / name).read_bytes() == (outputs[1] / name).read_bytes(), name
    parallel_prepare(binary, wrapper, outputs[0])


def prepare_tree(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob('*')) if path.is_file()}


def parallel_prepare(binary, wrapper, inventory):
    trees = []
    for jobs in (1, 4):
        prepared = subprocess.run([sys.executable, wrapper, '--binary', binary, 'prepare', inventory / 'shaders.code',
                                   inventory / 'compute-recipes.txt', '--jobs', str(jobs)], capture_output=True, text=True)
        lines = prepared.stdout.splitlines()
        assert lines, prepared.stderr
        root = Path(lines[0])
        try:
            assert prepared.returncode == 0, prepared.stdout + prepared.stderr
            assert lines[-1] == '6 modules, recipe status {0: 6}', lines
            trees.append((prepare_tree(root), lines[1:]))
        finally:
            shutil.rmtree(root, ignore_errors=True)
    sequential, parallel = trees
    assert len(sequential[0]['results.tsv'].splitlines()) == 6
    assert sequential[0].keys() == parallel[0].keys()
    for name, content in sequential[0].items():
        if not name.endswith('translate.log'):
            assert content == parallel[0][name], name
    assert sequential[1] == parallel[1]
    assert sum(name.endswith('compute.kpm') for name in sequential[0]) == 7


def reuse_inventory(binary, wrapper, work, source):
    missing_assets = work / 'no-such-assets'
    base = [sys.executable, wrapper, '--binary', binary, 'inventory', missing_assets]
    refused = subprocess.run([*base, work / 'reuse-none', '--reuse-inventory', source], capture_output=True, text=True)
    assert refused.returncode == 64 and 'needs --graphics-bundle' in refused.stderr, refused.stderr
    empty = work / 'empty-inventory'
    empty.mkdir()
    refused = subprocess.run([*base, work / 'reuse-empty', '--reuse-inventory', empty, '--graphics-bundle', work / 'no-bundle'],
                             capture_output=True, text=True)
    assert refused.returncode == 66 and 'not a finished inventory' in refused.stderr, refused.stderr
    assert not (work / 'reuse-empty').exists()
    reused = work / 'reuse-output'
    failed = subprocess.run([*base, reused, '--reuse-inventory', source, '--program-recipes',
                             '--graphics-bundle', work / 'no-bundle'], capture_output=True, text=True)
    assert failed.returncode != 0
    for name in ('shaders.code', 'creation-records.bin', 'compute-recipes.txt', 'shipped.kpm', 'report.json'):
        assert (reused / name).read_bytes() == (source / name).read_bytes(), name


def program_recipes(binary, wrapper, work, assets, shader):
    incomplete = subprocess.run([sys.executable, wrapper, '--binary', binary, 'inventory', assets, work / 'incomplete',
                                 '--program-recipes'], capture_output=True, text=True)
    assert incomplete.returncode != 0 and 'store programs lack creation headers' in incomplete.stderr, incomplete.stderr
    assert not (work / 'incomplete' / 'compute-recipes.txt').exists()
    complete = work / 'complete'
    complete.mkdir()
    (complete / 'pack.ushaderbytecode').write_bytes(create_archive(shader))
    output = work / 'per-program'
    subprocess.run([sys.executable, wrapper, '--binary', binary, 'inventory', complete, output, '--program-recipes'],
                   check=True)
    recipes = output / 'compute-recipes.txt'
    marker, *rows = recipes.read_text().splitlines()
    assert marker == 'kyty compute recipes 2' and len(rows) == 1, rows
    digest, *fields = rows[0].split()
    assert fields == ['8', '4', '1', '0', '0', '0', '0'], rows
    reuse_inventory(binary, wrapper, work, output)
    prepared = subprocess.run([sys.executable, wrapper, '--binary', binary, 'prepare', output / 'shaders.code', recipes],
                              capture_output=True, text=True)
    lines = prepared.stdout.splitlines()
    assert lines, prepared.stderr
    root = Path(lines[0])
    try:
        assert prepared.returncode == 0, prepared.stdout + prepared.stderr
        assert root.parent == binary.parent and root.name.startswith('compute-'), root
        assert (root / 'results.tsv').read_text().splitlines() == [f'{digest}\t0\t0']
        cache = root / '_PipelineCache'
        marker, *modules = (cache / 'shaders.compute.kpm').read_text().splitlines()
        assert marker == '# kyty pipeline manifest v1'
        assert len(modules) == 1 and f' cs code={digest} ' in modules[0], modules
        assert ' ithreads' not in modules[0] and ' dims' not in modules[0], modules
        assert (cache / 'shaders.code').read_bytes() == (output / 'shaders.code').read_bytes()
        assert lines[-1] == '1 modules, recipe status {0: 1}', lines
    finally:
        shutil.rmtree(root, ignore_errors=True)
    signatures = work / 'signatures.kpm'
    signatures.write_text('# kyty pipeline manifest v1\n'
                          f'M a cs code={digest} t=8,4,1 fm=0 tid=1 dims\n'
                          f'M b cs code={digest} cur=4294967295 t=8,4,1 fm=0 tid=1 dims ithreads\n'
                          f'M c cs code={digest} t=8,4,1 fm=0 tid=1 dims async\n'
                          f'M d cs code={digest} t=16,4,1 fm=0 tid=1\n'
                          'M e cs code=0123456789abcdef t=8,4,1 tid=1\n')
    recorded = subprocess.run([sys.executable, wrapper, '--binary', binary, 'prepare', output / 'shaders.code', recipes,
                               '--signatures', signatures], capture_output=True, text=True)
    lines = recorded.stdout.splitlines()
    assert lines, recorded.stderr
    root = Path(lines[0])
    try:
        assert recorded.returncode == 0, recorded.stdout + recorded.stderr
        marker, *modules = (root / '_PipelineCache' / 'shaders.compute.kpm').read_text().splitlines()
        assert len(modules) == 1 and f' cs code={digest} ' in modules[0], modules
        assert ' dims' not in modules[0] and ' ithreads' not in modules[0] and ' cur=' not in modules[0], modules
        assert ' t=16,4,1' not in modules[0], modules
        assert lines[-1] == '1 modules, recipe status {0: 1}, 1 signature programs without header recipe', lines
        assert 'have no header recipe and are not prepared' in recorded.stderr, recorded.stderr
        assert (root / 'unprepared.txt').read_text() == '0123456789abcdef\n'
    finally:
        shutil.rmtree(root, ignore_errors=True)
    unreadable = work / 'unreadable.kpm'
    unreadable.write_text('# kyty pipeline manifest v1\n'
                          f'M a cs code={digest} ud=zz t=8,4,1 fm=0 tid=1 dims\n')
    synthesized = subprocess.run([sys.executable, wrapper, '--binary', binary, 'prepare', output / 'shaders.code', recipes,
                                  '--signatures', unreadable], capture_output=True, text=True)
    lines = synthesized.stdout.splitlines()
    assert lines, synthesized.stderr
    root = Path(lines[0])
    try:
        assert synthesized.returncode == 0, synthesized.stdout + synthesized.stderr
        log = (root / f'{digest}-0' / 'translate.log').read_text()
        assert 'Ignored 1 incompatible signature records' in log and 'No readable signature record' in log, log
        marker, *modules = (root / '_PipelineCache' / 'shaders.compute.kpm').read_text().splitlines()
        assert len(modules) == 1 and ' dims' not in modules[0] and ' ithreads' not in modules[0], modules
        assert lines[-1] == '1 modules, recipe status {0: 1}', lines
    finally:
        shutil.rmtree(root, ignore_errors=True)
    shader_order_metadata(binary, wrapper, work)


def create_multi_archive(shaders):
    def lz4_literal(blob):
        extra = len(blob) - 15
        return b'\xf0' + b'\xff' * (extra // 255) + bytes([extra % 255]) + blob
    packed = [lz4_literal(s) for s in shaders]
    body = bytearray()
    entries = bytearray()
    for raw, comp in zip(shaders, packed):
        entries += struct.pack('<QIIB', len(body), len(comp), len(raw), 0)
        body += comp
    return (struct.pack('<5I', 2, 0, 0, 0, len(shaders)) + bytes(entries)
            + struct.pack('<2I', 0, 0) + bytes(body))


def shader_order_metadata(binary, wrapper, work):
    assets = work / 'order-assets'
    assets.mkdir()
    s0 = create_compute_shader(code=(0xBF810000, 10, 0, 0))
    s1 = create_compute_shader(code=(0xBF810000, 11, 0, 0))
    (assets / 'ShaderArchive-Game_Chunk0-SF_PS5.ushaderbytecode').write_bytes(create_multi_archive([s0, s1]))
    (assets / 'ShaderArchive-Global-SF_PS5.ushaderbytecode').write_bytes(create_archive(s1))
    out = work / 'order-inventory'
    subprocess.run([sys.executable, wrapper, '--binary', binary, 'inventory', assets, out], check=True)
    order_lines = (out / 'shader-order.txt').read_text(encoding='utf-8').splitlines()
    assert order_lines[0] == '# kyty shader order v1', order_lines
    rows = [line.split() for line in order_lines[1:]]
    assert len(rows) == 2, rows
    assert int(rows[0][1]) == 0 and int(rows[0][2]) == 0 and int(rows[0][3]) == 1, rows
    assert int(rows[1][1]) == 1 and int(rows[1][2]) == 0 and int(rows[1][3]) == 2, rows

    global_only = work / 'order-global-only'
    global_only.mkdir()
    (global_only / 'ShaderArchive-Global-SF_PS5.ushaderbytecode').write_bytes(create_archive(s1))
    global_out = work / 'order-global-inventory'
    subprocess.run([sys.executable, wrapper, '--binary', binary, 'inventory', global_only, global_out], check=True)
    g_rows = [line.split() for line in (global_out / 'shader-order.txt').read_text(encoding='utf-8').splitlines()[1:]]
    assert len(g_rows) == 1 and g_rows[0][0] == rows[0][0], (g_rows, rows)
    assert rows[0][0] != rows[1][0], rows

    pak_assets = work / 'order-pak-assets'
    pak_assets.mkdir()
    (pak_assets / 'pakchunk0-PS5.pak').write_bytes(
        create_pak('ShaderArchive-Game_Chunk0-SF_PS5.ushaderbytecode', create_archive(s0)))
    pak_out = work / 'order-pak-inventory'
    subprocess.run([sys.executable, wrapper, '--binary', binary, 'inventory', pak_assets, pak_out], check=True)
    p_rows = [line.split() for line in (pak_out / 'shader-order.txt').read_text(encoding='utf-8').splitlines()[1:]]
    assert len(p_rows) == 1 and p_rows[0][0] == rows[1][0] and int(p_rows[0][1]) == 1, (p_rows, rows)

    def make_iostore_lib(group_id, payload_len):
        return (
            struct.pack('<III', 1, 0, 0)
            + struct.pack('<I', 1) + group_id
            + struct.pack('<II', 0, 0)
            + struct.pack('<I', 1) + struct.pack('<IIII', 0, 0, payload_len, payload_len)
            + struct.pack('<I', 0)
        )

    def create_iostore_pair(toc_path, ucas_path, payloads):
        block_size = 4096
        chunks = []
        for idx, payload in enumerate(payloads):
            grp_id = struct.pack('<11sB', f'grp{idx:08d}'.encode('ascii'), 9)
            lib_id = struct.pack('<11sB', f'lib{idx:08d}'.encode('ascii'), 8)
            chunks.append((lib_id, make_iostore_lib(grp_id, len(payload))))
            chunks.append((grp_id, payload))
        ids = bytearray()
        spans = bytearray()
        blocks = bytearray()
        ucas = bytearray()
        for idx, (cid, data) in enumerate(chunks):
            offset = idx * block_size
            ids += cid
            spans += offset.to_bytes(5, 'big') + len(data).to_bytes(5, 'big')
            blocks += offset.to_bytes(5, 'little') + len(data).to_bytes(3, 'little') + len(data).to_bytes(3, 'little') + b'\x00'
            ucas += data + b'\x00' * (block_size - len(data))
        header = bytearray(144)
        header[0:16] = b'-==--==--==--==-'
        header[16] = 3
        struct.pack_into('<7I', header, 20, 144, len(chunks), len(chunks), 12, 0, 0, block_size)
        struct.pack_into('<I', header, 52, 1)
        toc_path.write_bytes(bytes(header) + bytes(ids) + bytes(spans) + bytes(blocks))
        ucas_path.write_bytes(bytes(ucas))

    io_assets = work / 'order-iostore-assets'
    io_assets.mkdir()
    create_iostore_pair(io_assets / 'pakchunk2-ps5.utoc', io_assets / 'pakchunk2-ps5.ucas', [s0, s1])
    io_out = work / 'order-iostore-inventory'
    subprocess.run([sys.executable, wrapper, '--binary', binary, 'inventory', io_assets, io_out], check=True)
    io_rows = [line.split() for line in (io_out / 'shader-order.txt').read_text(encoding='utf-8').splitlines()[1:]]
    assert len(io_rows) == 2, io_rows
    assert [r[0] for r in io_rows] == [rows[1][0], rows[0][0]], (io_rows, rows)
    assert int(io_rows[0][1]) == 3 and int(io_rows[0][2]) == 0 and int(io_rows[0][3]) == 2, io_rows
    assert int(io_rows[1][1]) == 3 and int(io_rows[1][2]) == 1 and int(io_rows[1][3]) == 2, io_rows
    assert b'\r' not in (io_out / 'shader-order.txt').read_bytes()

    def create_multi_pak(items):
        stored = bytearray()
        index_entries = bytearray()
        for name, payload in items:
            raw_name = name.encode() + b'\0'
            entry_header = struct.pack('<3QI', len(stored), len(payload), len(payload), 0) + bytes(20) + struct.pack('<BI', 0, 0)
            stored += entry_header + payload
            index_entries += struct.pack('<I', len(raw_name)) + raw_name + entry_header
        index = struct.pack('<I', 1) + b'\0' + struct.pack('<I', len(items)) + bytes(index_entries)
        trailer = struct.pack('<2I2Q', 0x5A6F12E1, 3, len(stored), len(index)) + bytes(20)
        return bytes(stored) + index + trailer

    inline_assets = work / 'order-inline-pak-assets'
    inline_assets.mkdir()
    (inline_assets / 'pakchunk0-PS5.pak').write_bytes(create_multi_pak([('a.uexp', s0), ('b.uexp', s1)]))
    inline_out = work / 'order-inline-pak-inventory'
    subprocess.run([sys.executable, wrapper, '--binary', binary, 'inventory', inline_assets, inline_out], check=True)
    inline_bytes = (inline_out / 'shader-order.txt').read_bytes()
    assert b'\r' not in inline_bytes
    inline_rows = [line.split() for line in inline_bytes.decode('utf-8').splitlines()[1:]]
    assert len(inline_rows) == 2, inline_rows
    assert [int(r[1]) for r in inline_rows] == [1, 1], inline_rows
    assert [int(r[2]) for r in inline_rows] == [0, 1], inline_rows
    assert [int(r[3]) for r in inline_rows] == [0, 0], inline_rows


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(), Path(__file__).resolve().parents[2])
