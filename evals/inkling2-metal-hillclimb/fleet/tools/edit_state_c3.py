#!/usr/bin/python3
"""State file item 10: the Round 34 c3 bullets (unique anchors; dry run by default; backup in /tmp/dir1).

usage: edit_state_c3.py a <Part A time>                 the c3 bullet 'REGISTERED' in front of the c2 result bullet
       edit_state_c3.py b <Part A time> <submit time> <job id> <job name> <bundle> <ledger line> <gbrain id>    the c3 bullet rewritten as SUBMITTED
       edit_state_c3.py c                                 (after the job ended: done by the close-out tool of that pass, not here)
Add --write to apply.
"""
import os, shutil, sys, datetime, textwrap
F = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
WRITE = '--write' in sys.argv
args = [a for a in sys.argv[1:] if a != '--write']
src = open(F).read()
A = '    - c2 - ENDED 2026-12-12T00:17:09Z and MEASURED (the history and the hypothesis are on the next bullet)'
assert src.count(A) == 1, src.count(A)
if args[0] == 'a':
    t = args[1]
    NEW = ('    - c3 - REGISTERED in Part A at {t} (record/FLEET.md, "Round 34, climb round c3"): a second PROFILE round, op-level - no A/B arm, no verdict; the standing '
           'number stays 40.432. Hypothesis (INFERRED): the SMALL groups of the node arm (under 1 MB of sources per token) take at least 50 % of that arm\'s '
           'serialized GPU time; falsified below 30 %. Candidate binary = the c1 tree (c1d8ffcd + the fourteen dspark-*.patch files) + ONE diagnostic patch '
           '`dspark-nodeprof.patch` (inactive unless GGML_METAL_NODE_PROFILE is set); harness = the c2 harness + the NODEPROF record (tools/nodeprof_harness.py; '
           'local gate r34-local/gate-nodeprof); arms: warm-up | settle | 6 x sweep-d0 (T again) | 2 x sweep-x-node-d0 (GGML_METAL_NODE_PROFILE=8). Reading: '
           '`tools/m3uns_nodeprof.py 3` (result file record/results/m3uns-c3-m3ultra-<bundle>.json, written once; MLflow once). ORDER STILL TO RUN, each once: '
           '(1) the aggregated diagnostic patch, (2) the harness derivation + the local gate, (3) the reading tool + its self-test, (4) `tools/make_m3uns_c3.py` '
           '(dry run, then --write), (5) `git -C sync-main diff --quiet c1d8ffcd HEAD -- llama_cpp scripts evals/inkling2-metal-hillclimb/job` empty, (6) '
           '`tools/submit_m3uns.py 3 --write` ONCE, (7) the trail row c3 submitted, the ledger line, gbrain, this file, the README, the refresh + push. The '
           'local diagnostic that precedes it: r34-local/nodeprof/ (tools/nodeprof_agg.py, tools/nodeprof_layer.py) - a decode compute is 11473 nodes = 8342 '
           'fusion groups = 4264 GPU dispatches per token (88.8 per layer x 48); local times never count.').format(t=t)
    lines = textwrap.fill(NEW, width=148, subsequent_indent='      ').split('\n')
    out = src.replace(A, '\n'.join(lines) + '\n' + A, 1)
elif args[0] == 'b':
    t, st, jid, jname, bid, led, gb = args[1:8]
    assert jid.startswith('job_') and bid and led.startswith('line ') and gb.startswith('#'), args[1:8]
    i = src.index('    - c3 - REGISTERED in Part A at ' + t)
    j = src.index(A, i)
    NEW = ('    - c3 - SUBMITTED {st}: job `{jid}`, name `{jname}`, bundle `{bid}` - a second PROFILE round (op-level), registered in Part A at {t} (record/FLEET.md, '
           '"Round 34, climb round c3"): no A/B arm, no verdict; the standing number stays 40.432. Hypothesis (INFERRED): the SMALL groups of the node arm (under '
           '1 MB of sources per token) take at least 50 % of that arm\'s serialized GPU time; falsified below 30 %. Candidate binary = the c1 tree + ONE diagnostic '
           'patch `dspark-nodeprof.patch` (inactive unless GGML_METAL_NODE_PROFILE is set); harness = the c2 harness + the NODEPROF record (tools/nodeprof_harness.py; '
           'local gate r34-local/gate-nodeprof); arms: warm-up | settle | 6 x sweep-d0 (T again) | 2 x sweep-x-node-d0 (GGML_METAL_NODE_PROFILE=8). Spec by '
           '`tools/make_m3uns_c3.py`, submitted ONCE by `tools/submit_m3uns.py 3 --write`; trail row c3 submitted; ledger {led}; gbrain {gb}. WHEN THE c3 JOB ENDS: '
           '(a) `bash tools/save_logs.sh fleet-jobs-all.json`; (b) in ONE step `/usr/bin/python3 tools/m3uns_nodeprof.py 3 --write && .venv-mlflow/bin/python '
           'tools/mlflow_export.py --write <the result file it names>`; INVALID -> the ONE `jy rerun {jid}`; invalid twice -> NOT MEASURED: tell the operator and '
           'STOP; valid -> the STATE line, the table, the small / large split, the bounds; (c) Part B (tools/record_entry.py), the trail row c3 measured, the ledger '
           'line, gbrain, this file items 5 and 10, the README; (d) round c4: ONE hypothesis with its bound from the c3 table, in Part A BEFORE its spec; its candidate '
           'is developed on the local gate host (local runs never count) and goes to the lab as an A/B job of the baseline command; (e) refresh + push, the pass note, '
           'a short reply.').format(st=st, jid=jid, jname=jname, bid=bid, t=t, led=led, gb=gb)
    lines = textwrap.fill(NEW, width=148, subsequent_indent='      ').split('\n')
    out = src[:i] + '\n'.join(lines) + '\n' + src[j:]
else:
    raise SystemExit('phase a or b')
assert out != src
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), last[:40]
print('lines {} -> {}'.format(len(src.split('\n')), len(out.split('\n'))))
if WRITE:
    os.makedirs('/tmp/dir1', exist_ok=True)
    if not os.path.exists('/tmp/dir1/STATE.before-c3.md'):
        shutil.copy2(F, '/tmp/dir1/STATE.before-c3.md')
    open(F, 'w').write(out)
    print('WRITTEN', datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
else:
    print('dry run')
