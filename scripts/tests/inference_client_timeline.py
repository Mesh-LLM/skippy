"""Offline timeline hygiene/failure checks; no GPU qualification."""

import os
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from lib import inference_client_timeline as timeline
from lib.inference_timeline_summary import summarize


class TimelineTests(unittest.TestCase):
    def test_profiler_launch_clears_credentials_and_selects_graph_mode(self):
        with TemporaryDirectory() as temporary, patch.dict(os.environ, {
                'JIANYANG_API_KEY': 'offline-secret', 'HF_TOKEN': 'offline-secret', 'PATH': '/bin'}):
            with patch.object(timeline.shutil, 'which', return_value='/bin/nsys'):
                capture = timeline.Timeline(Path(temporary))
            args = capture.wrap(['/binary/skippy', 'serve'])
            self.assertEqual(args[:2], ['/usr/bin/env', '-i'])
            self.assertNotIn('offline-secret', '\n'.join(args))
            self.assertNotIn('JIANYANG_API_KEY', capture.env)
            self.assertIn('--cuda-graph-trace=graph', args)

    def test_preflight_checks_installed_help_and_raw_storage_is_outside_artifacts(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch.object(timeline.shutil, 'which', return_value='/bin/nsys'):
                capture = timeline.Timeline(output)
            help_text = '--session-new --session --wait --cuda-graph-trace --cpuctxsw --output --sample --kill'
            with patch.object(capture, 'run', return_value=help_text), \
                    patch.object(timeline.platform, 'node', return_value=timeline.registration()['hostname']):
                with capture:
                    private = capture.private
                    self.assertFalse(private.is_relative_to(output))
                    (private / 'sensitive.nsys-rep').write_text('not uploaded')
                self.assertFalse(private.exists())
                self.assertFalse(list(output.rglob('*.nsys-rep')))

    def test_failure_shuts_down_exact_session_and_removes_private_reports(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch.object(timeline.shutil, 'which', return_value='/bin/nsys'):
                capture = timeline.Timeline(output)
            capture.temporary = TemporaryDirectory()
            capture.private = Path(capture.temporary.name)
            (capture.private / 'private.sqlite').write_text('private')
            capture.launched = True
            with patch.object(capture, 'run', return_value='stopped') as run:
                capture.__exit__(RuntimeError, RuntimeError('request failed'), None)
                run.assert_called_once_with(['shutdown', '--session=' + capture.session, '--kill=sigterm'])
            self.assertFalse(capture.private.exists())
            self.assertEqual(timeline.read_json(output / 'timeline-proof.json')['status'], 'failed')

    def test_named_session_shutdown_precedes_generic_process_cleanup(self):
        with patch.object(timeline.shutil, 'which', return_value='/bin/nsys'):
            capture = timeline.Timeline(Path('/unused'))
        capture.launched = True
        events = []
        with patch.object(capture, 'run', side_effect=lambda args: events.append('shutdown')), \
                patch.object(timeline, 'stop', side_effect=lambda child: events.append('process cleanup')):
            capture.close_server(Mock())
            capture.shutdown()
        self.assertEqual(events, ['shutdown', 'process cleanup'])

    def test_collection_stops_named_session_even_when_request_fails(self):
        with patch.object(timeline.shutil, 'which', return_value='/bin/nsys'):
            capture = timeline.Timeline(Path('/unused'))
        with patch.object(capture, 'run', return_value='stopped') as run:
            with self.assertRaisesRegex(RuntimeError,'request failure'):
                with capture.collection_window():
                    raise RuntimeError('request failure')
            run.assert_called_once_with(['stop','--session='+capture.session],timeout=180)
        self.assertIn('capture_stop_after_ns',capture.proof)

    def test_session_commands_also_use_clean_environment(self):
        with patch.object(timeline.shutil, 'which', return_value='/bin/nsys'):
            capture = timeline.Timeline(Path('/unused'))
        with patch.object(timeline, 'command', return_value='ok') as run:
            capture.run(['stop', '--session=fixture'])
            self.assertFalse(run.call_args.kwargs['inherit_env'])
            self.assertEqual(run.call_args.kwargs['overrides'], capture.env)

    def test_summary_exports_only_numeric_activity_and_cuda_api_names(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'trace.sqlite'
            with sqlite3.connect(path) as db:
                db.execute('CREATE TABLE StringIds(id,value)')
                db.executemany('INSERT INTO StringIds VALUES (?,?)', [(1,'cudaGraphLaunch_v10000'), (2,'SECRET=offline')])
                db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start,end,correlationId)')
                db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (?,?,?)',[(1,10,1),(5,15,2)])
                db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,nameId)')
                db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)', [(1,2,1),(3,4,2)])
                db.execute('CREATE TABLE TARGET_INFO_ENV_VAR(value)')
                db.execute("INSERT INTO TARGET_INFO_ENV_VAR VALUES ('SECRET=offline')")
            result = summarize(path)
            self.assertNotIn('SECRET', str(result))
            self.assertNotIn('TARGET_INFO_ENV_VAR', result['tables'])
            self.assertEqual(len(result['tables']['CUPTI_ACTIVITY_KIND_GRAPH_TRACE']),2)
            self.assertEqual(len(result['tables']['CUPTI_ACTIVITY_KIND_RUNTIME']),1)
            self.assertEqual(result['api_counts']['CUPTI_ACTIVITY_KIND_RUNTIME'][1]['api'],'unresolved')

    def test_high_volume_api_calls_are_aggregated_while_graph_launches_are_retained(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'trace.sqlite'
            with sqlite3.connect(path) as db:
                db.execute('CREATE TABLE StringIds(id,value)')
                db.executemany('INSERT INTO StringIds VALUES (?,?)',[(1,'cudaGraphLaunch'),(2,'cudaEventQuery')])
                db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start,end)')
                db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (1,10)')
                db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,nameId)')
                db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,2)',[(i,i+1) for i in range(100)])
                db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1,2,1)')
            with patch('lib.inference_timeline_summary.MAX_ROWS',4):
                result=summarize(path)
            self.assertEqual(len(result['tables']['CUPTI_ACTIVITY_KIND_RUNTIME']),1)
            self.assertEqual(result['api_counts']['CUPTI_ACTIVITY_KIND_RUNTIME'][1]['count'],100)
            self.assertFalse(result['omitted_interval_tables'])

    def test_no_gpu_execution_cannot_be_reported_as_attribution(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'empty.sqlite'
            sqlite3.connect(path).close()
            with self.assertRaisesRegex(ValueError, 'no complete bounded GPU execution'):
                summarize(path)


if __name__ == '__main__':
    unittest.main()
