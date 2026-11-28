"""Bounded main-only graph timeline; raw profiler files never enter artifacts."""

import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from contextlib import contextmanager

from .ci_artifacts import digest, read_json, write_json
from .ci_process import command, stop, time_budget
from .inference_client import ROOT, expected_body, prompts
from .inference_client_noise import measure as noise_measure, parse
from .inference_stream_capture import capture_stream
from .inference_timeline_summary import summarize

REGISTRATION = ROOT / 'ci/inference-client-timeline.json'


def registration():
    return read_json(REGISTRATION)


def schedule(baseline, configuration):
    design = registration()
    if baseline != design['baseline_sha'] or configuration != design['configuration']:
        raise ValueError('timeline requires its registered main/configuration')
    return [{'experiment': 'client-timeline', 'round': arm, 'arm': 'a', 'source_sha': baseline}
            for arm in range(design['arms'])]


class Timeline:
    def __init__(self, output):
        self.output = output
        self.session = 'skippy' + uuid.uuid4().hex
        self.nsys = shutil.which('nsys')
        if self.nsys is None:
            raise ValueError('nsys unavailable; timeline NOT RUN')
        self.env = {key: os.environ[key] for key in ('PATH', 'HOME', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES')
                    if key in os.environ}
        self.env.update(LANG='C.UTF-8', HF_HUB_OFFLINE='1')
        self.launched = False
        self.closed = False
        self.proof = {'registration': registration(), 'status': 'incomplete', 'trace_mode': 'graph',
                      'environment_names': sorted(self.env), 'raw_profiles_uploaded': False}

    def run(self, args, timeout=60):
        return command([self.nsys, *args], timeout=timeout, overrides=self.env,
                       inherit_env=False, capture_stdout=True, stderr=subprocess.STDOUT)

    def __enter__(self):
        if platform.node() != registration()['hostname']:
            raise ValueError('timeline requires original pilot host')
        self.temporary = tempfile.TemporaryDirectory(prefix='skippy-private-timeline-')
        self.private = Path(self.temporary.name)
        try:
            self.proof['nsys_version'] = self.run(['--version'])
            for verb, flags in {'launch': ('--session-new', '--wait', '--cuda-graph-trace'),
                                'start': ('--session', '--output', '--sample', '--cpuctxsw'),
                                'stop': ('--session',), 'shutdown': ('--session', '--kill')}.items():
                help_text = self.run([verb, '--help'])
                (self.output / f'nsys-{verb}-help.txt').write_text(help_text)
                if any(flag not in help_text for flag in flags):
                    raise ValueError(f'installed nsys {verb} lacks required documented flags')
        except BaseException:
            self.temporary.cleanup()
            raise
        return self

    def wrap(self, args):
        self.launched = True
        # env -i protects the raw report even if the job carries dispatch credentials.
        return ['/usr/bin/env', '-i', *[f'{k}={v}' for k, v in sorted(self.env.items())], self.nsys,
                'launch', '--session-new=' + self.session, '--wait=primary', '--trace=cuda,osrt',
                '--cuda-graph-trace=graph', *args]

    def measure(self, model, output):
        # Native startup, quality, streaming smoke and these two long warmups precede collection.
        warmups = []
        for index in range(2):
            warm = next(p for p in prompts(model) if p['bucket'] == 'warm-2')
            request = expected_body(model, warm)
            text = request['messages'][0]['content'].split('\n', 1)[1]
            request['messages'][0]['content'] = f'T{900+index}\n{text}'
            result = capture_stream(request)
            warmups.append({'request': request, **result, 'parsed': parse(result['raw_sse'], request)})
        write_json(output / 'timeline-warmups.json', warmups)
        with self.collection_window():
            self.proof['capture_start_before_ns'] = time.perf_counter_ns()
            self.proof['start_log'] = self.run(['start', '--session=' + self.session,
                                               '--sample=none', '--cpuctxsw=none',
                                               '--output=' + str(self.private / 'capture')])
            self.proof['capture_start_after_ns'] = time.perf_counter_ns()
            with time_budget(100):
                noise_measure(model, output, registered=registration(), sender=capture_stream)
        reports = list(self.private.glob('*.nsys-rep'))
        if len(reports) != 1:
            raise ValueError('timeline requires exactly one completed private profiler report')
        report = reports[0]
        sqlite = self.private / 'capture.sqlite'
        self.run(['export', '--type=sqlite', '--output=' + str(sqlite), str(report)], timeout=180)
        self.proof['raw_report_sha256'] = digest(report)
        self.proof['sqlite_sha256'] = digest(sqlite)
        write_json(output / 'timeline-intervals.json', summarize(sqlite))
        # The pinned analyzer may lack graph-only activity support. Preserve that limitation.
        try:
            result = command([str(ROOT / 'scripts/inferencekit.sh'), 'nsys', 'analyze', str(sqlite), '--json'],
                             timeout=180, capture_stdout=True,
                             overrides={'INFERENCEKIT_RUNS_DIR': str(self.private / 'analysis')})
            (output / 'inferencekit-timeline.json').write_text(result)
        except subprocess.CalledProcessError as error:
            self.proof['pinned_analyzer_limitation'] = f'exit {error.returncode}; numeric graph intervals retained'
        self.proof['status'] = 'diagnostic-complete'

    @contextmanager
    def collection_window(self):
        # Nsight 2025.3 start has no --duration. An independent watchdog stops
        # the named collection even while a request/cleanup blocks.
        done, lock, errors = threading.Event(), threading.Lock(), []
        stopped = False
        def finish():
            nonlocal stopped
            with lock:
                if not stopped:
                    self.proof['capture_stop_before_ns'] = time.perf_counter_ns()
                    self.proof['stop_log'] = self.run(['stop', '--session=' + self.session], timeout=180)
                    self.proof['capture_stop_after_ns'] = time.perf_counter_ns()
                    stopped = True
        def watchdog():
            if not done.wait(110):
                self.proof['watchdog_triggered'] = True
                try:
                    finish()
                except BaseException as error:
                    errors.append(error)
        watcher = threading.Thread(target=watchdog, daemon=True)
        watcher.start()
        try:
            yield
        finally:
            done.set()
            try:
                finish()
            finally:
                watcher.join(timeout=190)
            if watcher.is_alive() or errors or self.proof.get('watchdog_triggered'):
                raise RuntimeError('timeline capture exceeded watchdog or stop failed')

    def shutdown(self):
        if self.launched and not self.closed:
            self.proof['shutdown_log'] = self.run(['shutdown', '--session=' + self.session, '--kill=sigterm'])
            self.closed = True

    def close_server(self, server):
        # Finish the named session before generic process-tree cleanup; the
        # interactive profiler daemon can otherwise outlive its launch CLI.
        try:
            self.shutdown()
        finally:
            stop(server)

    def __exit__(self, kind, error, traceback):
        try:
            self.shutdown()
        except BaseException as cleanup_error:
            self.proof.update(status='failed', cleanup_error=str(cleanup_error))
            raise
        finally:
            if error is not None:
                self.proof.update(status='failed', error=str(error))
            self.proof['raw_profile_policy'] = 'Analyzed locally then removed; never uploaded without user review'
            try:
                write_json(self.output / 'timeline-proof.json', self.proof)
            finally:
                self.temporary.cleanup()
