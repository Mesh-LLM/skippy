"""Require per-request native ABI timing coverage for the host-gap diagnostic."""

import json
import os
from collections import Counter
from contextlib import contextmanager
from statistics import mean, median

from .ci_artifacts import digest, read_json, write_json

TRACE_ENV = 'SKIPPY_TELEMETRY_OTLP_FILE'
CALL = 'native.skippy_iteration_batch_sampled'


@contextmanager
def trace_context(output):
    previous = os.environ.get(TRACE_ENV)
    os.environ[TRACE_ENV] = str(output / 'phases.jsonl')
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(TRACE_ENV, None)
        else:
            os.environ[TRACE_ENV] = previous


def leaf_calls(spans):
    # Some runtime layers nest wrappers around the same ABI call. Count the
    # innermost interval, never multiply those wrappers into extra iterations.
    pairs = sorted({(int(s['startTimeUnixNano']), int(s['endTimeUnixNano'])) for s in spans},
                   key=lambda p: (p[0], -p[1]))
    return [p for i, p in enumerate(pairs) if i+1 == len(pairs)
            or not (p[0] <= pairs[i+1][0] and pairs[i+1][1] <= p[1])]


def verify_trace(output):
    path = output / 'phases.jsonl'
    spans = []
    with path.open() as stream:
        for line in stream:
            for resource in json.loads(line).get('resourceSpans', []):
                for scope in resource.get('scopeSpans', []):
                    spans.extend(scope.get('spans', []))
    counts = Counter(s['name'] for s in spans)
    if not counts[CALL] or not counts['stage.scheduler_feature_iteration']:
        raise ValueError('host-gap diagnostic lacks native ABI and scheduler timing coverage')
    requests = read_json(output / 'client-noise.json')['samples']
    calls = [s for s in spans if s['name'] == CALL]
    rows = []
    for request in requests:
        begin = request['started_wall_ns']
        end = begin + request['completed_ns'] - request['started_ns']
        selected = [s for s in calls if begin <= int(s['startTimeUnixNano'])
                    and int(s['endTimeUnixNano']) <= end]
        leaves = leaf_calls(selected)
        required = request['request']['max_tokens'] - 1
        if not required <= len(leaves) <= required + 9 or any(a >= b for a, b in leaves):
            raise ValueError('host-gap diagnostic has incomplete or ambiguous per-request native calls')
        durations = [(b-a)/1e6 for a, b in leaves]
        gaps = [(b[0]-a[1])/1e6 for a, b in zip(leaves, leaves[1:])]
        if any(v < 0 for v in gaps):
            raise ValueError('host-gap native leaf calls overlap')
        rows.append({'id': request['id'], 'bucket': request['bucket'], 'leaf_calls': len(leaves),
                     'native_call_ms': {'mean': mean(durations), 'median': median(durations)},
                     'between_native_calls_ms': {'mean': mean(gaps), 'median': median(gaps)}})
    proof = {'status': 'diagnostic-complete', 'trace_sha256': digest(path), 'span_counts': dict(counts),
             'requests': rows, 'scope': 'Observed with debug telemetry; no performance qualification',
             'limitations': ['Wall-clock request joins assume no host clock step during a request',
                             'Native ABI spans include all native work, not just GPU execution',
                             'Inner sampler spans may be unavailable in a static executable; missing detail is NOT RUN',
                             'Debug telemetry adds overhead; these requests never enter sizing or final acquisition']}
    write_json(output / 'client-phase-proof.json', proof)
    return proof
