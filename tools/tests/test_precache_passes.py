import json
import os
import runpy
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PRECACHE = Path(__file__).resolve().parents[1] / 'precache' / 'precache'
MAGIC = 0x3145444F4359544B


def make_code_store(path, entries):
    data = bytearray(struct.pack('<Q', MAGIC))
    for digest, words in entries:
        data.extend(struct.pack('<QII', int(digest, 16), words, 1))
        data.append(0)
    path.write_bytes(bytes(data))


def make_fake_binary(directory):
    record = directory / 'invoked.json'
    body = (
        'import json, os, sys\n'
        'from pathlib import Path\n'
        f'rec = Path({str(record)!r})\n'
        'args = sys.argv[1:]\n'
        'cache = Path(args[0]) / "_PipelineCache"\n'
        'manifest_dir = cache\n'
        'if "--manifest-dir" in args:\n'
        '    manifest_dir = Path(args[args.index("--manifest-dir") + 1])\n'
        'manifests = {p.name: p.read_text(encoding="utf-8") for p in sorted(manifest_dir.glob("*.kpm"))}\n'
        'manifest_text = next(iter(manifests.values()), "")\n'
        'use_files = list(manifest_dir.glob("*.use"))\n'
        'use_text = use_files[0].read_text(encoding="utf-8") if use_files else None\n'
        'manifest_has_cr = any(b"\\r" in p.read_bytes() for p in sorted(manifest_dir.glob("*.kpm")))\n'
        'use_has_cr = any(b"\\r" in p.read_bytes() for p in use_files)\n'
        'live_manifests = {p.name: p.read_text(encoding="utf-8") for p in sorted(cache.glob("*.kpm"))}\n'
        'rt_dir = cache / "rt-stats"\n'
        'rt_manifests = {p.name: p.read_text(encoding="utf-8") for p in sorted(rt_dir.glob("*.kpm"))} if rt_dir.is_dir() else {}\n'
        'code_files = [p.name for p in sorted(manifest_dir.glob("*.code"))]\n'
        'rec.write_text(json.dumps({"argv": args, "env": {k: v for k, v in os.environ.items() if k.startswith("KYTY_PRECACHE_")}, "manifest_dir": str(manifest_dir), "code_files": code_files, "manifests": manifests, "manifest": manifest_text, "use": use_text, "manifest_has_cr": manifest_has_cr, "use_has_cr": use_has_cr, "live_manifests": live_manifests, "rt_stats_manifests": rt_manifests}), encoding="utf-8")\n'
        'sys.exit(int(os.environ.get("FAKE_RC", "0")))\n'
    )
    if os.name == 'nt':
        script = directory / 'fake_precache.py'
        script.write_text(body, encoding='utf-8')
        wrapper = directory / 'fake_precache.cmd'
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding='utf-8')
        return wrapper, record
    wrapper = directory / 'fake_precache'
    wrapper.write_text(f'#!{sys.executable}\n' + body, encoding='utf-8')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper, record


class PrecachePassesTest(unittest.TestCase):
    def setUp(self):
        self.mod = runpy.run_path(str(PRECACHE))
        self.h_vs = '0000000000000001'
        self.h_ps = '0000000000000002'
        self.h_cs_small = '0000000000000003'
        self.h_cs_big = '0000000000000004'
        self.h_back = '0000000000000005'
        self.manifest_lines = [
            '# kyty pipeline manifest v1',
            f'M 000000000001 vs code={self.h_vs}',
            f'M 000000000002 ps code={self.h_ps} back={self.h_back}',
            f'M 000000000003 cs code={self.h_cs_small}',
            f'M 000000000004 cs code={self.h_cs_big}',
            'P v=000000000001 p=000000000002 c0=R8Unorm',
            'T 0000000000000010 a=1',
        ]
        self.words = {
            self.h_vs: 100,
            self.h_ps: 150,
            self.h_back: 200,
            self.h_cs_small: 50,
            self.h_cs_big: 2000,
        }

    def test_stage_filters_and_prunes_pipelines(self):
        gfx_text, gfx_stats, _ = self.mod['filter_manifest'](self.manifest_lines, stage='graphics')
        self.assertEqual(gfx_stats['modules_out'], 2)
        self.assertEqual(gfx_stats['pipelines_out'], 1)
        self.assertEqual(gfx_stats['layouts_out'], 1)
        self.assertNotIn(' cs ', gfx_text)
        self.assertIn('P v=000000000001 p=000000000002', gfx_text)
        self.assertIn('T 0000000000000010', gfx_text)

        cs_text, cs_stats, _ = self.mod['filter_manifest'](self.manifest_lines, stage='compute')
        self.assertEqual(cs_stats['modules_out'], 2)
        self.assertEqual(cs_stats['pipelines_out'], 0)
        self.assertEqual(cs_stats['layouts_out'], 0)
        self.assertNotIn(' vs ', cs_text)
        self.assertNotIn('P ', cs_text)
        self.assertNotIn('T ', cs_text)

    def test_max_words_sums_back_and_prunes_pipelines(self):
        text, stats, _ = self.mod['filter_manifest'](
            self.manifest_lines, max_words=300, word_counts=self.words)
        self.assertEqual(stats['modules_out'], 2)
        self.assertEqual(stats['pipelines_out'], 0)
        self.assertIn('000000000001 vs', text)
        self.assertIn('000000000003 cs', text)
        self.assertNotIn('000000000002 ps', text)
        self.assertNotIn('000000000004 cs', text)

    def test_size_order_sorts_modules_and_hashes(self):
        text, _, ordered = self.mod['filter_manifest'](
            self.manifest_lines, size_order=True, word_counts=self.words)
        mids = [line.split()[1] for line in text.splitlines() if line.startswith('M ')]
        self.assertEqual(mids, ['000000000001', '000000000002', '000000000003', '000000000004'])
        self.assertEqual(ordered, [self.h_vs, self.h_ps, self.h_cs_small, self.h_cs_big])

    def test_size_order_compute_statistical_three_tiers(self):
        lines = [
            '# kyty pipeline manifest v1',
            'M 000000000010 cs code=0000000000000010 t=64,1,1 lds=128',
            'M 000000000011 cs code=0000000000000011 t=64,1,1 lds=128',
            'M 000000000012 cs code=0000000000000012 t=64,1,1 lds=128',
            'M 000000000013 cs code=0000000000000013 t=64,1,1 lds=128',
            'M 000000000014 cs code=0000000000000014 t=64,1,1 lds=128',
            'M 000000000020 cs code=0000000000000020 t=8,8,1',
            'M 000000000021 cs code=0000000000000021 t=8,8,1 lds=256',
            'M 000000000030 cs code=0000000000000030 t=64,1,1 lds=128',
        ]
        words = {
            '0000000000000010': 900,
            '0000000000000011': 700,
            '0000000000000012': 800,
            '0000000000000013': 1200,
            '0000000000000014': 600,
            '0000000000000020': 1500,
            '0000000000000021': 1100,
            '0000000000000030': 300,
        }
        text, _, ordered = self.mod['filter_manifest'](lines, stage='compute', size_order=True, word_counts=words)
        mids = [line.split()[1] for line in text.splitlines() if line.startswith('M ')]
        expected = [
            '000000000030',
            '000000000021',
            '000000000020',
            '000000000014',
            '000000000011',
            '000000000012',
            '000000000010',
            '000000000013',
        ]
        self.assertEqual(mids, expected)
        self.assertEqual(ordered, [f'0000{mid}' for mid in expected])

    def test_size_order_graphics_before_compute_in_stage_all(self):
        lines = [
            '# kyty pipeline manifest v1',
            'M 000000000001 vs code=00000000000000a1',
            'M 000000000002 ps code=00000000000000a2',
            'M 000000000003 mesh code=00000000000000a3',
            'M 000000000004 cs code=00000000000000a4 t=64,1,1 lds=128',
        ]
        words = {
            '00000000000000a1': 800,
            '00000000000000a2': 1200,
            '00000000000000a3': 600,
            '00000000000000a4': 50,
        }
        text, _, ordered = self.mod['filter_manifest'](lines, stage='all', size_order=True, word_counts=words)
        mids = [line.split()[1] for line in text.splitlines() if line.startswith('M ')]
        self.assertEqual(mids, ['000000000003', '000000000001', '000000000002', '000000000004'])
        self.assertEqual(ordered, [
            '00000000000000a3',
            '00000000000000a1',
            '00000000000000a2',
            '00000000000000a4',
        ])

    def test_from_kpm_and_select_combinations(self):
        kpm = {self.h_vs, self.h_ps, self.h_back, self.h_cs_small}
        sel = {self.h_ps, self.h_cs_small}
        text, stats, _ = self.mod['filter_manifest'](
            self.manifest_lines, stage='compute', kpm_hashes=kpm, select_hashes=sel)
        self.assertEqual(stats['modules_out'], 1)
        self.assertIn(self.h_cs_small, text)

    def test_driver_stages_filtered_pass_and_restores_original_even_on_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            cache = work / '_PipelineCache'
            cache.mkdir(parents=True)
            stem = 'PPSA00001_01.000.000'
            make_code_store(cache / f'{stem}.code', self.words.items())
            shared = cache / f'{stem}.shared.kpm'
            original_text = '\n'.join(self.manifest_lines) + '\n'
            shared.write_text(original_text, encoding='utf-8')
            fake_bin, record = make_fake_binary(root)

            env = {k: v for k, v in os.environ.items() if not k.startswith('KYTY_PRECACHE_')}
            env['FAKE_RC'] = '124'
            res = subprocess.run([
                sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                '--stage', 'graphics', '--size-order', '--budget', '120',
                '--workers', '3', '--driver-jobs', '2',
            ], capture_output=True, text=True, env=env)
            self.assertEqual(res.returncode, 124, res.stderr)
            self.assertEqual(shared.read_text(encoding='utf-8'), original_text)
            self.assertFalse((cache / f'{stem}.use').exists())

            info = json.loads(record.read_text(encoding='utf-8'))
            self.assertIn('--manifest-dir', info['argv'])
            self.assertNotEqual(Path(info['manifest_dir']).resolve(), cache.resolve())
            self.assertEqual(info['code_files'], [])
            self.assertEqual(info['live_manifests'][f'{stem}.shared.kpm'], original_text)
            self.assertIn('120', info['argv'])
            self.assertIn('--workers', info['argv'])
            self.assertIn('3', info['argv'])
            self.assertIn('--driver-jobs', info['argv'])
            self.assertIn('2', info['argv'])
            self.assertNotIn(' cs ', info['manifest'])
            self.assertIn(self.h_vs, info['use'])
            self.assertNotIn('KYTY_PRECACHE_WORKERS', info['env'])
            self.assertNotIn('KYTY_PRECACHE_DRIVER_JOBS', info['env'])
            self.assertNotIn('KYTY_PRECACHE_CPUS', info['env'])
            self.assertFalse(info['manifest_has_cr'])
            self.assertFalse(info['use_has_cr'])

    def test_driver_preserves_symlink_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_dir = root / 'store'
            store_dir.mkdir()
            target = store_dir / 'shared.kpm'
            original_text = '\n'.join(self.manifest_lines) + '\n'
            target.write_text(original_text, encoding='utf-8')
            work = root / 'work'
            cache = work / '_PipelineCache'
            cache.mkdir(parents=True)
            stem = 'PPSA00001_01.000.000'
            make_code_store(cache / f'{stem}.code', self.words.items())
            link = cache / f'{stem}.shared.kpm'
            try:
                os.symlink(target, link)
            except OSError:
                self.skipTest('symlinks require elevated privileges on this Windows host')
            fake_bin, _ = make_fake_binary(root)
            res = subprocess.run([
                sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                '--stage', 'compute',
            ], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(os.path.islink(link))
            self.assertEqual(target.read_text(encoding='utf-8'), original_text)

    def test_driver_empty_selection_returns_65_without_running_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            cache = work / '_PipelineCache'
            cache.mkdir(parents=True)
            stem = 'PPSA00001_01.000.000'
            make_code_store(cache / f'{stem}.code', self.words.items())
            (cache / f'{stem}.shared.kpm').write_text('\n'.join(self.manifest_lines) + '\n', encoding='utf-8')
            empty_sel = root / 'sel.txt'
            empty_sel.write_text('ffffffffffffffff\n', encoding='utf-8')
            fake_bin, record = make_fake_binary(root)
            res = subprocess.run([
                sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                '--select', str(empty_sel),
            ], capture_output=True, text=True)
            self.assertEqual(res.returncode, 65)
            self.assertFalse(record.exists())

    def test_invalid_cli_arguments_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_sel = root / 'bad.txt'
            bad_sel.write_text('not-a-hash\n', encoding='utf-8')
            store = root / 'a.code'
            make_code_store(store, self.words.items())
            manifest = root / 'a.kpm'
            manifest.write_text('\n'.join(self.manifest_lines) + '\n', encoding='utf-8')
            for flag in (['--max-words', '0'], ['--budget', '0'], ['--workers', '0'], ['--driver-jobs', '0']):
                res = subprocess.run([sys.executable, str(PRECACHE), 'driver', str(root), *flag],
                                     capture_output=True, text=True)
                self.assertEqual(res.returncode, 2, flag)
            res = subprocess.run([
                sys.executable, str(PRECACHE), 'filter', str(store), str(manifest),
                '--output', str(root / 'out.kpm'), '--select', str(bad_sel),
            ], capture_output=True, text=True)
            self.assertEqual(res.returncode, 2)

    def test_filter_subcommand_writes_manifest_and_use_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root / 'a.code'
            make_code_store(store, self.words.items())
            manifest = root / 'a.kpm'
            manifest.write_text('\n'.join(self.manifest_lines) + '\n', encoding='utf-8')
            out = root / 'out.kpm'
            use = root / 'out.use'
            res = subprocess.run([
                sys.executable, str(PRECACHE), 'filter', str(store), str(manifest),
                '--output', str(out), '--use-order', str(use), '--max-words', '500', '--size-order',
            ], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertNotIn(b'\r', out.read_bytes())
            self.assertNotIn(b'\r', use.read_bytes())
            self.assertIn('000000000003 cs', out.read_text(encoding='utf-8'))
            self.assertNotIn('000000000004 cs', out.read_text(encoding='utf-8'))
            self.assertEqual(use.read_text(encoding='utf-8').splitlines(), [
                '# kyty shader use order v1',
                'S',
                self.h_vs,
                self.h_ps,
                self.h_cs_small,
            ])

    def test_filter_use_order_without_size_order_deduplicates_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root / 'a.code'
            make_code_store(store, self.words.items())
            manifest = root / 'dup.kpm'
            manifest.write_text('\n'.join([
                '# kyty pipeline manifest v1',
                f'M 000000000001 cs code={self.h_cs_small}',
                f'M 000000000002 cs code={self.h_cs_small} t=64,1,1',
                f'M 000000000003 vs code={self.h_vs}',
            ]) + '\n', encoding='utf-8')
            out = root / 'out.kpm'
            use = root / 'out.use'
            res = subprocess.run([
                sys.executable, str(PRECACHE), 'filter', str(store), str(manifest),
                '--output', str(out), '--use-order', str(use),
            ], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(use.read_text(encoding='utf-8').splitlines(), [
                '# kyty shader use order v1',
                'S',
                self.h_vs,
                self.h_cs_small,
            ])

    def test_detect_driver_cache_inputs_without_code_does_not_duplicate_compound_kpm(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            compute_kpm = cache / 'PPSA00001_01.000.compute.kpm'
            compute_kpm.write_text('\n'.join(self.manifest_lines) + '\n', encoding='utf-8')
            stem, title, version, manifests, code_path = self.mod['detect_driver_cache_inputs'](cache)
            self.assertEqual(stem, 'PPSA00001_01.000')
            self.assertEqual(title, 'PPSA00001')
            self.assertEqual(version, '01.000')
            self.assertEqual(manifests, [compute_kpm])
            self.assertIsNone(code_path)

            plain_kpm = cache / 'PPSA00001_01.000.kpm'
            plain_kpm.write_text('\n'.join(self.manifest_lines) + '\n', encoding='utf-8')
            _, _, _, manifests_both, _ = self.mod['detect_driver_cache_inputs'](cache)
            self.assertEqual(manifests_both, [compute_kpm, plain_kpm])

    def test_driver_rt_stats_sees_filtered_manifest_and_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            cache = work / '_PipelineCache'
            rt_dir = cache / 'rt-stats'
            rt_dir.mkdir(parents=True)
            stem = 'PPSA00001_01.000.000'
            make_code_store(cache / f'{stem}.code', self.words.items())
            shared = cache / f'{stem}.shared.kpm'
            original_text = '\n'.join(self.manifest_lines) + '\n'
            shared.write_text(original_text, encoding='utf-8')
            stale_rt = rt_dir / f'{stem}.shared.kpm'
            stale_rt.write_text(original_text, encoding='utf-8')
            fake_bin, record = make_fake_binary(root)

            env = {k: v for k, v in os.environ.items() if not k.startswith('KYTY_PRECACHE_')}
            env.pop('KYTY_NATIVE_RT', None)
            env['KYTY_RT_STATS'] = '1'
            env['FAKE_RC'] = '124'
            res = subprocess.run([
                sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                '--stage', 'graphics', '--size-order',
            ], capture_output=True, text=True, env=env)
            self.assertEqual(res.returncode, 124, res.stderr)
            self.assertEqual(shared.read_text(encoding='utf-8'), original_text)
            self.assertEqual(stale_rt.read_text(encoding='utf-8'), original_text)
            self.assertFalse((cache / f'{stem}.use').exists())
            self.assertFalse((rt_dir / f'{stem}.use').exists())

            info = json.loads(record.read_text(encoding='utf-8'))
            self.assertIn('--manifest-dir', info['argv'])
            self.assertNotIn(' cs ', info['manifest'])
            self.assertIsNotNone(info['use'])
            self.assertIn(self.h_vs, info['use'])
            self.assertEqual(info['live_manifests'][f'{stem}.shared.kpm'], original_text)
            self.assertEqual(info['rt_stats_manifests'][f'{stem}.shared.kpm'], original_text)

    def test_driver_forwards_stop_marker_on_posix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            cache = work / '_PipelineCache'
            cache.mkdir(parents=True)
            stem = 'PPSA00001_01.000.000'
            make_code_store(cache / f'{stem}.code', self.words.items())
            (cache / f'{stem}.shared.kpm').write_text('\n'.join(self.manifest_lines) + '\n', encoding='utf-8')
            fake_bin, record = make_fake_binary(root)
            stop_marker = str(root / 'custom.stop')
            env = {k: v for k, v in os.environ.items() if not k.startswith('KYTY_PRECACHE_')}
            env['KYTY_PRECACHE_STOP_MARKER'] = stop_marker
            env['FAKE_RC'] = '0'
            import importlib.machinery
            import importlib.util
            loader = importlib.machinery.SourceFileLoader('precache_mod_stop', str(PRECACHE))
            spec = importlib.util.spec_from_loader(loader.name, loader)
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            class FakeOs:
                name = 'posix'
                def __getattr__(self, item):
                    return getattr(os, item)
            import contextlib
            orig_os = mod.os
            orig_gpu_lock = mod.gpu_lock
            orig_run_guarded = mod.run_guarded
            captured = {}
            def fake_run_guarded(cmd, root_arg, log_arg, payload=None, env=None):
                captured['env'] = dict(env or {})
                return 0
            mod.os = FakeOs()
            mod.gpu_lock = lambda _path: contextlib.nullcontext()
            mod.run_guarded = fake_run_guarded
            old_env = os.environ.get('KYTY_PRECACHE_STOP_MARKER')
            os.environ['KYTY_PRECACHE_STOP_MARKER'] = stop_marker
            try:
                old_argv = sys.argv
                sys.argv = [
                    str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                    '--stage', 'graphics', '--size-order',
                ]
                rc = mod.main()
            finally:
                sys.argv = old_argv
                mod.os = orig_os
                mod.gpu_lock = orig_gpu_lock
                mod.run_guarded = orig_run_guarded
                if old_env is None:
                    os.environ.pop('KYTY_PRECACHE_STOP_MARKER', None)
                else:
                    os.environ['KYTY_PRECACHE_STOP_MARKER'] = old_env
            self.assertEqual(rc, 0)
            self.assertEqual(captured['env'].get('KYTY_PRECACHE_STOP_MARKER'), stop_marker)

    def test_code_word_counts_rejects_truncation_and_skips_scan_mark(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            truncated = root / 'trunc.code'
            truncated.write_bytes(struct.pack('<QQII', MAGIC, 1, 10, 64) + b'\x00' * 10)
            with self.assertRaises(ValueError):
                self.mod['code_word_counts'](truncated)
            scan_mark = root / 'scan.code'
            make_code_store(scan_mark, [('0000000000000000', 4), (self.h_vs, 120)])
            self.assertEqual(self.mod['code_word_counts'](scan_mark), {self.h_vs: 120})

    def test_driver_preserves_multi_manifest_names_and_modules_only_expected_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            cache = work / '_PipelineCache'
            cache.mkdir(parents=True)
            stem = 'PPSA00001_01.000.000'
            make_code_store(cache / f'{stem}.code', self.words.items())
            shared = cache / f'{stem}.shared.kpm'
            compute = cache / f'{stem}.compute.kpm'
            shared.write_text('# kyty pipeline manifest v1\n'
                              f'M 000000000001 vs code={self.h_vs}\n'
                              f'M 000000000003 cs code={self.h_cs_small}\n', encoding='utf-8')
            compute.write_text('# kyty pipeline manifest v1\n'
                               f'M 000000000004 cs code={self.h_cs_big}\n', encoding='utf-8')
            fake_bin, record = make_fake_binary(root)
            res = subprocess.run([
                sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                '--stage', 'compute', '--modules-only', '--expected-device', 'sig123',
            ], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            info = json.loads(record.read_text(encoding='utf-8'))
            self.assertEqual(sorted(info['manifests'].keys()), [f'{stem}.compute.kpm', f'{stem}.shared.kpm'])
            self.assertIn('000000000003 cs', info['manifests'][f'{stem}.shared.kpm'])
            self.assertIn('000000000004 cs', info['manifests'][f'{stem}.compute.kpm'])
            self.assertIn('--modules-only', info['argv'])
            self.assertIn('--expected-device', info['argv'])
            self.assertIn('sig123', info['argv'])
            self.assertEqual(info['live_manifests'][f'{stem}.shared.kpm'], shared.read_text(encoding='utf-8'))
            self.assertEqual(info['live_manifests'][f'{stem}.compute.kpm'], compute.read_text(encoding='utf-8'))

    def test_driver_denylist_scans_staged_manifests_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            cache = work / '_PipelineCache'
            cache.mkdir(parents=True)
            stem = 'PPSA00001_01.000'
            make_code_store(cache / f'{stem}.code', self.words.items())
            shared = cache / f'{stem}.shared.kpm'
            shared.write_text('\n'.join(self.manifest_lines) + '\n', encoding='utf-8')
            policy = root / 'driver-deny.json'
            policy.write_text(json.dumps({
                'version': 1,
                'device': 'KytyPC2:00001002:000073bf:00000001:0123456789abcdef0123456789abcdef',
                'shader_header': '00' * 26,
                'programs': [self.h_cs_big],
            }), encoding='utf-8')
            fake_bin, record = make_fake_binary(root)
            res_gfx = subprocess.run([
                sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                '--stage', 'graphics', '--denylist', str(policy),
            ], capture_output=True, text=True)
            self.assertEqual(res_gfx.returncode, 0, res_gfx.stderr)
            info_gfx = json.loads(record.read_text(encoding='utf-8'))
            self.assertNotIn('--exclude-device', info_gfx['argv'])

            res_cs = subprocess.run([
                sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                '--stage', 'compute', '--denylist', str(policy),
            ], capture_output=True, text=True)
            self.assertEqual(res_cs.returncode, 0, res_cs.stderr)
            info_cs = json.loads(record.read_text(encoding='utf-8'))
            self.assertIn('--exclude-device', info_cs['argv'])

    def test_filter_manifests_non_hex_ids_and_per_file_pipeline_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / 'a.kpm'
            b = root / 'b.kpm'
            a.write_text(
                '# kyty pipeline manifest v1\n'
                f'M v1 vs code={self.h_vs}\n'
                f'M p1 ps code={self.h_ps}\n'
                'P v=v1 p=p1 tag=other1234567\n',
                encoding='utf-8',
            )
            b.write_text(
                '# kyty pipeline manifest v1\n'
                f'M v2 vs code={self.h_vs}\n'
                'P v=v2 p=p1\n',
                encoding='utf-8',
            )
            filtered, stats, _ = self.mod['filter_manifests']([a, b], stage='graphics')
            self.assertEqual(stats['pipelines_in'], 2)
            self.assertEqual(stats['pipelines_out'], 1)
            self.assertIn('P v=v1 p=p1 tag=other1234567', filtered['a.kpm'])
            self.assertNotIn('P v=v2 p=p1', filtered['b.kpm'])

    def test_driver_denylist_ignores_stale_rt_stats_kpm_when_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            cache = work / '_PipelineCache'
            rt_stats = cache / 'rt-stats'
            rt_stats.mkdir(parents=True)
            stem = 'PPSA00001_01.000'
            make_code_store(cache / f'{stem}.code', self.words.items())
            (cache / f'{stem}.shared.kpm').write_text('\n'.join(self.manifest_lines) + '\n', encoding='utf-8')
            (rt_stats / f'{stem}.shared.kpm').write_text(
                f'# kyty pipeline manifest v1\nM 000000000004 cs code={self.h_cs_big}\n', encoding='utf-8')
            policy = root / 'driver-deny.json'
            policy.write_text(json.dumps({
                'version': 1,
                'device': 'KytyPC2:00001002:000073bf:00000001:0123456789abcdef0123456789abcdef',
                'shader_header': '00' * 26,
                'programs': [self.h_cs_big],
            }), encoding='utf-8')
            fake_bin, record = make_fake_binary(root)
            env = os.environ.copy()
            env.pop('KYTY_NATIVE_RT', None)
            env['KYTY_RT_STATS'] = '1'
            res = subprocess.run([
                sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                '--stage', 'graphics', '--denylist', str(policy),
            ], capture_output=True, text=True, env=env)
            self.assertEqual(res.returncode, 0, res.stderr)
            info = json.loads(record.read_text(encoding='utf-8'))
            self.assertNotIn('--exclude-device', info['argv'])

            bad_res = subprocess.run([
                sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                '--workers', '2048',
            ], capture_output=True, text=True)
            self.assertEqual(bad_res.returncode, 2)
            self.assertNotIn('Traceback', bad_res.stderr)
            conflict_res = subprocess.run([
                sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work),
                '--modules-only', '--compute-binaries',
            ], capture_output=True, text=True)
            self.assertEqual(conflict_res.returncode, 2)
            self.assertNotIn('Traceback', conflict_res.stderr)

    def test_detect_driver_cache_inputs_rejects_multiple_fallback_stems(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / 'PPSA00001_01.000.kpm').write_text('# kyty pipeline manifest v1\n', encoding='utf-8')
            (cache / 'PPSA00002_01.000.kpm').write_text('# kyty pipeline manifest v1\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                self.mod['detect_driver_cache_inputs'](cache)

    def test_driver_rejects_out_of_range_workers_and_driver_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            cache = work / '_PipelineCache'
            cache.mkdir(parents=True)
            stem = 'PPSA00001_01.000'
            (cache / f'{stem}.kpm').write_text('\n'.join(self.manifest_lines) + '\n', encoding='utf-8')
            fake_bin, _ = make_fake_binary(root)
            for flag in ('--workers', '--driver-jobs'):
                res = subprocess.run([
                    sys.executable, str(PRECACHE), '--binary', str(fake_bin), 'driver', str(work), flag, '2048',
                ], capture_output=True, text=True)
                self.assertNotEqual(res.returncode, 0)

    def test_detect_driver_cache_inputs_preserves_version_with_title_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / 'PPSA00001_01.000.kpm').write_text('\n'.join(self.manifest_lines) + '\n', encoding='utf-8')
            _, title, version, _, _ = self.mod['detect_driver_cache_inputs'](cache, title_override='PPSA99999')
            self.assertEqual(title, 'PPSA99999')
            self.assertEqual(version, '01.000')

    def test_empty_pipeline_stage_refs_are_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            lines = [
                '# kyty pipeline manifest v1',
                f'M 000000000001 vs code={self.h_vs}',
                'P c0=R8Unorm',
            ]
            text, stats, _ = self.mod['filter_manifest'](lines, stage='graphics')
            self.assertEqual(stats['pipelines_in'], 1)
            self.assertEqual(stats['pipelines_out'], 0)
            self.assertNotIn('P c0=R8Unorm', text)
            kpm = Path(tmp) / 'empty_refs.kpm'
            kpm.write_text('\n'.join(lines) + '\n', encoding='utf-8')
            filtered, m_stats, _ = self.mod['filter_manifests']([kpm], stage='graphics')
            self.assertEqual(m_stats['pipelines_in'], 1)
            self.assertEqual(m_stats['pipelines_out'], 0)
            self.assertNotIn('P c0=R8Unorm', filtered['empty_refs.kpm'])


if __name__ == '__main__':
    unittest.main()
