"""Offline scheduling-capability gates, not actual tracer qualification."""

import sqlite3
import json
import os
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from lib.inference_scheduling_probe import summarize


class SchedulingProbeTests(unittest.TestCase):
    def fixture(self, path):
        pid, main, worker, offset = 123, 123, 124, 1_000_000_000
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE SCHED_EVENTS(start,globalTid,cpu,isSchedIn)')
            db.execute('CREATE TABLE OSRT_API(start,end,globalTid,nameId)')
            db.execute('CREATE TABLE StringIds(id,value)')
            db.executemany('INSERT INTO StringIds VALUES (?,?)', [(1, 'usleep'), (2, 'SECRET=offline')])
            db.execute('CREATE TABLE TARGET_INFO_ENV_VAR(value)')
            db.execute("INSERT INTO TARGET_INFO_ENV_VAR VALUES ('SECRET=offline')")
            markers = []
            for i in range(32):
                start, end = 100_000 * i + 10_000, 100_000 * i + 80_000
                db.execute('INSERT INTO OSRT_API VALUES (?,?,?,1)', (start, end, (pid << 24) + main))
                for tid in (main, worker):
                    db.executemany('INSERT INTO SCHED_EVENTS VALUES (?,?,3,?)',
                                   [(start + 10_000, (pid << 24) + tid, 0),
                                    (end - 10_000, (pid << 24) + tid, 1)])
                markers.append({'before_ns': offset + start - 1000, 'after_ns': offset + end + 1000})
        return {'pid': pid, 'main_tid': main, 'worker_tid': worker, 'markers': markers}

    def test_exact_known_tids_clock_bounds_and_numeric_only_export(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'trace.sqlite'
            probe = self.fixture(path)
            result = summarize(path, probe)
            self.assertEqual(result['status'], 'preflight-capable')
            self.assertEqual(result['clock_offset_ns'], [999_999_000, 1_000_001_000])
            self.assertEqual(result['complete_sleep_markers'], 32)
            self.assertNotIn('SECRET', str(result))

    def test_missing_context_switches_or_markers_cannot_pass(self):
        for table in ('SCHED_EVENTS', 'OSRT_API'):
            with self.subTest(table=table), TemporaryDirectory() as temporary:
                path = Path(temporary) / 'trace.sqlite'
                probe = self.fixture(path)
                with sqlite3.connect(path) as db:
                    db.execute(f'DELETE FROM {table}')
                with self.assertRaises(ValueError):
                    summarize(path, probe)

    def test_wrong_process_and_ambiguous_transition_are_rejected(self):
        for mutation in ('UPDATE SCHED_EVENTS SET globalTid=globalTid+16777216',
                         'UPDATE SCHED_EVENTS SET isSchedIn=1'):
            with self.subTest(mutation=mutation), TemporaryDirectory() as temporary:
                path = Path(temporary) / 'trace.sqlite'
                probe = self.fixture(path)
                with sqlite3.connect(path) as db:
                    db.execute(mutation)
                with self.assertRaises(ValueError):
                    summarize(path, probe)

    def test_wide_application_clock_join_cannot_pass(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'trace.sqlite'
            probe = self.fixture(path)
            for marker in probe['markers']:
                marker['before_ns'] -= 100_000
                marker['after_ns'] += 100_000
            with self.assertRaisesRegex(ValueError, 'clock alignment'):
                summarize(path, probe)

    def test_preflight_clears_credentials_and_removes_raw_profiles(self):
        preflight = run_path(str(Path(__file__).resolve().parents[1] / 'inference-scheduling-preflight.py'))['preflight']
        private_dirs = []
        def command(args, **kwargs):
            self.assertFalse(kwargs['inherit_env'])
            self.assertNotIn('HF_TOKEN', kwargs['overrides'])
            self.assertNotIn('JIANYANG_API_KEY', kwargs['overrides'])
            if args[1:3] == ['profile', '--help']:
                return '--duration --cpuctxsw --sample --force-overwrite'
            if args[1] == 'profile':
                self.assertIn('--cpuctxsw=process-tree', args)
                self.assertIn('--sample=none', args)
                base = Path(next(a.split('=', 1)[1] for a in args if a.startswith('--output=')))
                private_dirs.append(base.parent)
                base.with_suffix('.nsys-rep').write_text('SECRET=private-profile')
                probe = self.fixture(base.with_suffix('.sqlite'))
                Path(args[args.index('--target') + 1]).write_text(json.dumps(probe))
            return 'ok'
        with TemporaryDirectory() as temporary, patch.dict(os.environ, {
                'HF_TOKEN': 'secret', 'JIANYANG_API_KEY': 'secret', 'JIANYANG_COMMIT': 'a' * 40}):
            output = Path(temporary)
            with patch.dict(preflight.__globals__, {
                    'platform': Mock(system=lambda: 'Linux', node=lambda: 'spark-a29c'),
                    'shutil': Mock(which=lambda _: '/fake/nsys'), 'command': command, 'source': lambda: 'a' * 40}):
                preflight(output)
            result = json.loads((output / 'scheduling-preflight.json').read_text())
            self.assertEqual(result['status'], 'preflight-capable')
            self.assertNotIn('SECRET', str(result))
            self.assertFalse(list(output.rglob('*.sqlite')))
            self.assertTrue(private_dirs)
            self.assertTrue(all(not p.exists() for p in private_dirs))

    def test_missing_tracer_retains_not_run_receipt(self):
        preflight = run_path(str(Path(__file__).resolve().parents[1] / 'inference-scheduling-preflight.py'))['preflight']
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch.dict(preflight.__globals__, {
                    'platform': Mock(system=lambda: 'Linux', node=lambda: 'spark-a29c'),
                    'shutil': Mock(which=lambda _: None)}):
                with self.assertRaisesRegex(ValueError, 'Nsight unavailable'):
                    preflight(output)
            result = json.loads((output / 'scheduling-preflight.json').read_text())
            self.assertEqual(result['status'], 'NOT RUN')


if __name__ == '__main__':
    unittest.main()
