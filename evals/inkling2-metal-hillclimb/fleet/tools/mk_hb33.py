#!/usr/bin/python3
"""mk_hb33.py - build the fleet-watch-33 prompt from the VERIFIED fleet-watch-32 file (asserted replacements only).

usage: mk_hb33.py [--write]
The in-flight paragraph is brought up to date for TWO jobs (the Round 36 round-zero job first, then the Round 34 c2 profile job), the target
is the +50 % on each device's round zero, and the pass order gains the r0 close-out before the c2 one.
The 'as written' time is the real write time. The file is created once (O_EXCL, mode 600) under recovery-src/.
"""
import hashlib
import json
import os
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-32-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-33-prompt.txt'
SCH = os.path.expanduser('~/.paseo/schedules/63e33f28.json')
write = '--write' in sys.argv

src = open(SRC, encoding='utf-8').read()
assert hashlib.sha256(src.encode()).hexdigest() == 'e44bdf07b0f41af05ae09c1692e3742b673d0dc4755b89118604d9a214941403', 'the 32 file as verified'
assert src.endswith('\n') and '\t' not in src and '\\' not in src
sch = json.load(open(SCH))
assert (sch.get('prompt') or '') == src[:-1] and len(sch['runs']) >= 8 and sch.get('status') == 'active', 'the 32 schedule as verified (8 runs or more)'

R = [
    # [0] the title line
    ("(fleet-watch-32, Round 34 - the M3 Ultra no-speculation climb M3U-NS, round c2 in flight - c1 KEPT, standing 40.432 tok/s at depth 0; Round 35",
     "(fleet-watch-33, TWO jobs in flight: Round 36 - the M1 Ultra no-speculation climb M1U-NS, its round-zero job; Round 34 - the M3 Ultra "
     "no-speculation climb M3U-NS, round c2 in flight - c1 KEPT, standing 40.432 tok/s at depth 0; the target of both climbs is +50 % on each "
     "device's round zero; Round 35"),
    # [2] the items of the plan
    ("(section 8; the climb is item 10, the M1 Ultra row is item 11)",
     "(section 8; the M3 Ultra climb is item 10, the M1 Ultra row is item 11, the M1 Ultra climb is item 12)"),
    # [4] and [10]: the earlier 100 tok/s answer becomes history
    ("the climb is read on the no-speculation column (\"no speculation\"); the 100 tok/s target is read on the M3 Ultra, \"this change, no "
     "speculation\" = the climb's standing number",
     "the climb is read on the no-speculation column (\"no speculation\"); the 100 tok/s target was then read on the M3 Ultra, \"this change, "
     "no speculation\" = the climb's standing number (superseded as the target at 18:55Z - the target below)"),
    ("(5) answered 2026-12-11: the 100 tok/s target is read on the M3 Ultra,", "(5) answered 2026-12-11: the 100 tok/s target was read on the M3 Ultra,"),
    ("the recurring dip on macstudio-2l0352;", "the recurring dip on macstudio-2l0352 (Round 36's round-zero job records the node's state to read its cause);"),
    # [4] the target
    ("TARGET: 100 tok/s (2.725 x = +172.5 % on the prior reading 36.698 - arithmetic on a measured number, not a measurement; on the STANDING "
     "number 40.432 tok/s since round 34 c1 it is 2.473 x = +147.3 %; the first milestone is 55.044 tok/s = 1.5 x the round-0 value 36.696). "
     "The +50 % of the opening request (1.5 x the round-0 value; 55.047 tok/s on the prior reading) is the FIRST MILESTONE: report it as a "
     "milestone and continue.",
     "TARGET OF BOTH CLIMBS (operator word 2026-12-11 18:42Z, with the hillclimb skill's arguments \"m1 ultra and m3 studio TPS target is 50%\": "
     "\"The hilclimb should include m1 ultra. Same % goal.\"; Part A 'Round 34, second addendum', 18:55:28Z): +50 % on each device's round "
     "zero - the M3 Ultra's is 55.044 tok/s (1.5 x the round-0 value 36.696; the standing number 40.432 is +10.189 %). A climb STOPS when a "
     "KEPT round's paired gain resolves at +50 % or more against the baseline arm: report (the rounds run, the wins kept, the measured delta "
     "from the original baseline, what was tried and rejected) and flag that the kept set needs its depth-0 qualification on the other five "
     "measurable devices before anything is proposed for PR #404; it also stops when the hypothesis space is exhausted. The 100 tok/s number "
     "of the earlier answer is NO LONGER a stopping condition."),
    # [8] the in-flight paragraph: the head
    ("In flight (as written 2026-12-11T17:15:46Z; the state file is authoritative): ONE lab job. (B) ROUND 35",
     "In flight (as written <NOW>; the state file is authoritative): TWO lab jobs. (C) ROUND 36 - the M1 Ultra no-speculation climb M1U-NS "
     "(operator word 18:42Z; Part A 'Round 36', registered 2026-12-11T18:56:16Z; trail record/decision-trail-m1ultra-nospec.tsv; state file "
     "item 12): the round-zero job `job_spv190m41ewarjz` (name skippy-inkling2-m1uns-r0-m1ultra-0695fccd2497; queued 2026-12-11T19:02:54Z, "
     "RUNNING on macstudio-2l0352 since 19:03:08Z - about 100 minutes once started, inferred; node macstudio-2l0352; spec "
     "recovery-src/specs/m1uns-r0-m1ultra.json; bundle 0695fccd2497 = the round-30 files with the M1U harness, which adds INKLING2_WARMUP_MIN "
     "- a sustained warm-up right before the timed phase - and a state line (load averages, thermal limits, the top-3 CPU process names) "
     "before and after every run; checkout c1d8ffcd). It is a NULL A/B that BUILDS the measurement: one binary (INKLING2_AB_ENV_ONLY=1, no "
     "patch), twelve repetitions after a ten-minute sustained warm-up; nothing is kept or reverted by it and the M1 Ultra has no round zero "
     "yet. The rule that adopts or refuses the procedure was written before the job: (a) valid, and the depth-0 null mean within +-1.0 % with "
     "a standard error <= 2.0 % -> this procedure is the baseline command of every M1U-NS round from c1 on; (b) anything else -> NOT a "
     "measurement procedure for this node: the state lines of the dipped runs are read for the cause; a cause a procedure can avoid -> a NEW "
     "round zero registered before any submit; no cause, or a second round zero failing the same way -> the M1 Ultra is reported NOT "
     "MEASURABLE to the operator and the climb STOPS. The check is never relaxed. (B) ROUND 35"),
    # [8] the c2 status
    ("queued 2026-12-11T15:08:11Z on macstudio-4f19n3 - still queued at the 17:15Z read - 127 minutes: the node is held by another workstream's "
     "job and two more of its jobs are queued ahead of c2 (lab view 17:15Z, read-only), so the start is not near (inferred)",
     "queued 2026-12-11T15:08:11Z - still queued at the 19:25Z read - 257 minutes: the node macstudio-4f19n3 is held by another workstream's "
     "running job and c2 waits for it (lab view 19:25Z, read-only; inferred)"),
    # [8] the standing number
    ("STANDING 40.432 tok/s = 24.733 ms per token (the first milestone 55.044 and the target 100 tok/s are NOT reached)",
     "STANDING 40.432 tok/s = 24.733 ms per token (the target 55.044 tok/s = +50 % is NOT reached)"),
    # [10] the closed rounds
    ("CLOSED - never submit, re-run, reduce or change their jobs: round 35 (the M1 Ultra row of PR #404: not measured a second time), round 33",
     "CLOSED - never submit, re-run, reduce or change their jobs: round 35 (the M1 Ultra row of PR #404: not measured a second time; the Round 36 "
     "climb is a different job and its readings are never copied into that row), round 33"),
    # [12] steps (2) and (3): the status pass and the r0 close-out come first
    ("(2) A job that has NOT ended is noted with its status only. If the c2 job has not ended: append the pass note (step 6), reply briefly "
     "with its status (round 35 in one line) and end the pass - never wait for a job in a sleep loop. (3) When the c2 job ENDS - the c2 order",
     "(2) A job that has NOT ended is noted with its status only (tools/status_pass4.py <status file> <lab view> <pass line> <pass note> "
     "--write builds the state file's in-flight paragraph, the pass line and the note from the data; it refuses when either job has left the "
     "active list). If NEITHER job has ended: append the pass note (step 7), reply briefly with both statuses (round 35 in one line) and end "
     "the pass - never wait for a job in a sleep loop. (3) When the r0 job ENDS - FIRST, before c2 (state file item 12, 'THE ORDER WHEN THE r0 "
     "JOB ENDS'): `bash tools/save_logs.sh fleet-jobs-all.json` (the log lands in job-logs/job_spv190m41ewarjz.log), then in ONE step "
     "`/usr/bin/python3 tools/m1uns_report.py 0 --write && .venv-mlflow/bin/python tools/mlflow_export.py --write "
     "m1uns-r0-m1ultra-0695fccd2497.json` (the reading tool is WRITTEN and self-tested - `tools/m1uns_report.py --selftest`; it reads the job "
     "log itself and writes its result file ONCE; never tools/reduce.py for it; the python of .venv-mlflow; MLflow ONCE, explicit file name "
     "only; never print the tracking URI or credentials), then its STATE line: INVALID - a failed job gets ONE re-run, `jy rerun "
     "job_spv190m41ewarjz`, never a second submit; failed twice -> round zero NOT MEASURED: record it, tell the operator and STOP; VALID - rule "
     "(a) or (b) as registered: (a) the procedure is the baseline command of every M1U-NS round: register round c1 in Part A BEFORE its spec "
     "(ONE hypothesis: the fourteen Metal-side bundle patches kept on the M3 Ultra raise depth-0 decode tok/s on the M1 Ultra by at least "
     "+1 %), build its bundle and spec (the model: tools/make_m1uns_r0.py, with INKLING2_AB_ENV_ONLY=0 and the fourteen patches in harness "
     "order), submit ONE job (`tools/submit_m1uns.py 1 --write`, once its EXPECT row is registered); (b) read the dipped runs' state lines: a "
     "cause a procedure can avoid -> a NEW round zero registered before any submit; otherwise report the M1 Ultra NOT MEASURABLE to the "
     "operator and STOP. In every case: Part B, the trail row, a ledger line (`tools/ledger_line.py m1uns ROUND_36_R0_<...> m1ultra "
     "job_spv190m41ewarjz '<context>' --write`), gbrain, state file items 5 and 12, the README, the record refresh + push, the pass note. "
     "(4) When the c2 job ENDS - the c2 order"),
    # [12] the renumbering and the stop rule
    (" (4) Round c3: ONE hypothesis with its bound from the profile,", " (5) Round c3: ONE hypothesis with its bound from the profile,"),
    ("(5) When the first milestone is passed (a resolving paired gain of +50 % or more against the baseline arm): report it as the FIRST "
     "MILESTONE and continue - the target is 100 tok/s. When the TARGET is reached (the candidate arm's mean of the kept runs is at least "
     "100.000 tok/s in a valid job, with a paired gain that resolves by the round's rule) or the hypothesis space is exhausted: stop climbing "
     "and report as the hillclimb skill requires",
     "(6) When the TARGET of a climb is reached (a KEPT round whose paired gain resolves at +50 % or more against the baseline arm; for the "
     "M3 Ultra: a candidate arm at 55.044 tok/s or more in a valid job) or its hypothesis space is exhausted: stop that climb and report as "
     "the hillclimb skill requires"),
    (" (6) Append a pass note to BOTH", " (7) Append a pass note to BOTH"),
    (" (7) Reply briefly - the operator wants short replies:", " (8) Reply briefly - the operator wants short replies:"),
    ("THIS schedule is fleet-watch-32 (created at the 8th run of fleet-watch-31 `f1ea73c5`, which is deleted once this one is verified; the "
     "state file is authoritative); its successor (fleet-watch-33, a NEW name;",
     "THIS schedule is fleet-watch-33 (created at the 8th run of fleet-watch-32 `63e33f28`, which is deleted once this one is verified; the "
     "state file is authoritative); its successor (fleet-watch-34, a NEW name;"),
    (" (9) ROUND 32 STAYS HELD", " (10) ROUND 32 STAYS HELD"),
    (" (8) Heartbeat: keep it alive ONLY", " (9) Heartbeat: keep it alive ONLY"),
]
out = src
for old, new in R:
    assert out.count(old) == 1, ('replacement count', out.count(old), old[:80])
    out = out.replace(old, new)
now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
assert out.count('<NOW>') == 1
print('counts: fleet-watch-32 %d -> %d | fleet-watch-33 %d -> %d | fleet-watch-34 %d -> %d | "100 tok/s" %d -> %d | "step 6" %d | chars %d -> %d' % (
    src.count('fleet-watch-32'), out.count('fleet-watch-32'), src.count('fleet-watch-33'), out.count('fleet-watch-33'), src.count('fleet-watch-34'),
    out.count('fleet-watch-34'), src.count('100 tok/s'), out.count('100 tok/s'), out.count('step 6'), len(src), len(out)))
assert out.count('job_spv190m41ewarjz') >= 3 and out.count('item 12') >= 3 and out.count('FIRST MILESTONE') == 0 and '\t' not in out and '\\' not in out
assert out.endswith('\n') and out.count('\n') == src.count('\n')
import re
steps = [int(x) for x in re.findall(r'\((\d+)\) (?:read the in-flight|A job that has NOT|When the r0 job|When the c2 job|Round c3|When the TARGET|Append a pass|Reply briefly|Heartbeat:|ROUND 32 STAYS)', out)]
assert steps == list(range(1, 11)), steps
if write:
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(out.replace('<NOW>', now))
    back = open(OUT, encoding='utf-8').read()
    assert back == out.replace('<NOW>', now)
    print('WROTE %s at %s: %d chars, sha256 %s' % (OUT, now, len(back), hashlib.sha256(back.encode()).hexdigest()))
    print('=====FILE=====')
    print(back, end='')
    print('=====END=====')
