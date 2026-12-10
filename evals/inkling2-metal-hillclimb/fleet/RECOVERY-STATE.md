# Fleet hill climb — state file (durable copy; survives a reboot)

Every pass reads this file FIRST, then acts, then updates sections 5, 6 and 10.
Written 2026-12-10T03:41Z by the fleet agent after the rebuild. /tmp is emptied when this Mac restarts: never keep the
only copy of anything there.

## 1. The goal (unchanged)

Make Skippy run the Q4 Inkling 2 Mini faster on every Apple Silicon device in the lab, and prove each gain by measuring
it on that device. Method: one change per round; the same model run on the real device with and without the change,
interleaved, several repetitions; clearly faster -> keep; not faster -> revert; nothing is committed or pushed.
The operator has set one numeric target (2026-12-10T05:12Z): **the M6 target is 100 tok/s on the fixed protocol** (M6 b
`macmini-2x4jx1`; the M6 a stays off-limits per the standing rules) - recorded in Part B of record/FLEET.md and the climb
trail `record/decision-trail-m6-100tps.tsv`. The other devices keep no numeric target (one third of each ceiling remains a
proposal only).

## 2. What happened on 2026-12-10

- About 02:57Z this Mac restarted (cause not known; the agent did not restart it) and macOS emptied /private/tmp.
- Lost then: the old working copy `/private/tmp/skippy-parity-work`, the old record (FLEET.md, ledger, results), the old
  `/tmp/rNN` tools, markers and note files.
- The operator then said "rebuild them". Everything below is rebuilt from primary sources (job logs on the lab, the job
  definitions, the gbrain mirror page). Nothing was retyped from memory.

## 3. What is rebuilt, and from what

| item | where | source | checked how |
|---|---|---|---|
| raw job logs | `job-logs/<job id>.log` (42 of 44 fleet jobs; the 2 in flight are not copied yet) | the lab control plane (`jy logs`) | sizes 23-90 KB; the M6 b sweep log has the same size as the copy made before the loss |
| result files | `record/results/*.json` (42, one per job) | each job's own log, by `tools/reduce.py` | 14 checks against the recovered text, all OK (7 round-18 depth-7 robust means, the 6 standing arms) |
| record | `record/FLEET.md` | Part A = the gbrain mirror page (generated from the original record, state as of 02:38Z); Part B = entries since | `tools/build_record.py` |
| ledger | `record/ledger-fleet.jsonl` (57 lines, each marked rebuilt) | the lab job table + the round outcomes of Part A | append-only from here |
| lab table | `record/LAB-TABLE.md` | `record/results/*.json` + `record/verdicts.json` (which arm stands, from Part A) | `tools/table.py --write` |
| patch bundles | `recovery-src/bundles/<bundle id>/` (9 bundles, patches + harness scripts) | the job definitions (`BUNDLE_1..n`) | each bundle id = first 12 hex of SHA-256 of its base64 text: 9 of 9 match |
| job definitions | `recovery-src/specs/<job id>.json` (44, mode 600; contain env: never print) | the lab | - |
| working copy | `worktree/` (an independent clone of the repo at `bc348d14`, the tip of `inkling2-dspark-parity`; clean; no patches applied yet) | `/Users/jdumay/code/skippy` (read only) | `git status` clean |
| recovered text | `recovery-src/gbrain-*.md` (the project page and 4 related pages) | gbrain | - |

Not rebuilt: the old helper scripts. They are rewritten only when needed, under `tools/`.

## 4. Tools (all under `/Users/jdumay/skippy-fleet-hillclimb/tools/`)

- `jobs_status.py <ids.json> <out.json>`: status only, for a list of job ids (`jy job` parsed; never prints env).
- `save_logs.sh [jobs.json]`: copies the log of every ENDED job that has no copy yet (one pass, no waiting loop).
- `reduce.py [--write] [--force] [<job id>...]`: one result file per job, from its log (dry run by default).
- `table.py [--write]`: the lab performance table from the result files and `record/verdicts.json`.
- `record_entry.py <markdown file> [--write]`: adds one dated section to Part B of `record/FLEET.md`.
- `recover_bundles.py [--write]`: extracts the patch bundles from the job definitions.
- `build_record.py`: built `record/FLEET.md` and the ledger once (do not run again without --force and a reason).
- `mlflow_export.py [--write]`: logs every result file as one run of MLflow experiment
  `skippy-inkling2-fleet-hillclimb` (tracking URI from the environment, never printed; run with the python of
  `.venv-mlflow`, MLflow 3.18.1). Call it right after `reduce.py --write` in the same step. Run ids:
  `record/mlflow-runs.json`.
- `ablog.py`: log reader shared by the tools.
- One-off job ids: `/usr/bin/python3 -c "import sys; sys.path.insert(0,'tools'); import jobs_status; print(jobs_status.one('<id>'))"`
  (prints id, name, status, times, machine only).
- PATH for `jy`: `export PATH=/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH`.
- Ledger entries are appended as one JSON line each: `{"id": "fleet-rNN", "status": "...", "note_utc": "<write time>",
  "device": "...", "jobs": "...", "context": "..."}`; the note time must equal the real write time.

## 5. Jobs (state read 2026-12-10T10:16:10Z)

| job | what | device | state |
|---|---|---|---|
| job_9sw57h37z32qbe7 | round 26 re-run (the ONE allowed re-run) | M2 Air `macbookair-jxgfd4` | succeeded 2026-12-10T04:28:39Z; log copied (`job-logs/`); reduced to `fleet-r26-m2air-rerun.json`; **KEPT** 04:49:32Z (Part B of record/FLEET.md) |
| job_j76qky2q7ktmtj6 | round 27: the iq4_nl thread shape (1,8) as the M5-generation default (H1) | M5 Pro A `macmini-g2hg9f` | running since 09:53:59Z (bundle `8f4a1385f678`; arms old/defaults/stock) |
| job_3yhjk7x41fa0a7r | round 27 (H1) | M5 Pro B `macmini-hk732f` | running since 09:54:06Z (same bundle) |
| job_nd8g9yykmr8d65w | round 27 control (H2, H3) | M1 Ultra `macstudio-2l0352` | queued since 09:53:57Z (same bundle; arms old/defaults/stock/iq4s2r8) |
| job_3cs4yv30meqxq4m | round 29 step 1: attention-kernel setting sweep | M3 Ultra `macstudio-4f19n3` | queued since 02:14:19Z (its node is busy with other users' jobs) |

All 43 other fleet jobs ended; their logs are copied and their result files reduced (43 in `record/results/`; 42 MLflow runs - the r26 re-run made 42 = 41 + 1). The three round-27 jobs and the round-29 sweep have no result yet.

## 6. Lab table (refreshed 2026-12-10T04:49Z from record/LAB-TABLE.md, built from the result files)

Tokens per second on the fixed test (4000-token context, 64 tokens generated, draft depth 7). Start = round 18 robust mean;
now = mean of 6 runs of the standing arm.

| Device | Start | Now | Change | Share of ceiling | Status |
|---|---:|---:|---:|---:|---|
| M1 Ultra | 68.83 | 71.73 | +4.2 % | 12.8 % of 560 | gain kept (round 25) |
| M2 Air | 15.07 | 14.89 | -1.2 % | 22.6 % of 66 | gain kept (round 26); the number is a lower bound |
| M3 Ultra | 153.29 | 152.99 | -0.2 % | 24.7 % of 620 | flat |
| M5 Pro A | 106.11 | 105.94 | -0.2 % | 47.9 % of 221 | flat; round 27 re-tests a +2.0 % candidate |
| M5 Pro B | 105.49 | 105.45 | -0.0 % | 47.7 % of 221 | flat; same candidate |
| M6 a | 71.74 | – | – | 58 % of 124 | not measured since the start |
| M6 b | 71.88 | 72.28 | +0.5 % | 58.8 % of 123 | small gain kept (round 22) |

Round 26 first job (INVALID, information only; robust means): old 14.852, with the change 16.056, without 14.715 (about
+9.5 %), measured while the machine carried a load of 1.45-2.57.
Round 29 lead (measured on the kernel alone, NOT in the full model): the M6 (GPU family 11) has no tuned setting for the
flash-attention vec kernel; the best setting (2, 4) is 1.81x / 1.84x faster at the two check points. Attention is about
13 % of a step, so the whole-model gain is probably a few percent at most (inference). Alternative setting: (4, 4).

## 7. Rules carried over (the full pre-registrations are in Part A of record/FLEET.md; apply them as written)

- Fixed test: 4000-token context, 64 greedy tokens per run, `-np 1 -fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0`,
  draft depth 7, 3 repetitions per run, interleaved arms x 6, identical outputs required (ids 280359ac9279c7e0) for a keep.
- A kept gain comes only from a valid job: the reference pair (`old` against `stock`) within 2.5 % of the device's
  reference value, standard error at most 1.5 % over at least 5 pairs. An invalid job gets ONE re-run, created with
  `jy rerun <first job id>` (`jy submit` of an identical definition is ignored by the lab).
- Round 26 (M2 Air; the exact gate_up kernel `ru_oh` as the M2 default in code; variant A on the round-25 patch; the job to
  read is the re-run `job_9sw57h37z32qbe7`): V2 (validity) = the reference pair `stock` against `old` on PAIRS 2-6 ONLY (the
  first pair is left out): the paired mean of pairs 2-6 must lie within 2.5 % of +1.51 % (the round-22 reference of this
  device) and its se must be <= 1.5 %. If V2 fails the job is invalid for the decision; the pre-registered fallback still
  reads H1 when the decision pair itself is clean - EVERY pair of `defaults` against `stock` at least +2.0 %, se <= 2.0 %,
  the spread of both arms <= 12 % - and the result is labelled 'kept with the reference arm disturbed in both jobs'; H2 is
  NEVER read on an invalid job; invalid without the fallback = UNDECIDED (nothing integrated). H1 = `defaults` against
  `stock`: paired mean >= +2.0 %, robust-mean gain >= +2.0 %, se <= 2.0 %, >= 5 of 6 pairs, ids `280359ac9279c7e0` in every
  run, the `ru_oh` proof lines in every `defaults` run and the `cg_oh` lines in every `stock` run. H2 = `off` against
  `defaults` (small-effect rule): >= +1.0 %, se <= 0.3 %, >= 5 of 6 pairs; KEPT H2 makes `off` the candidate of a later
  round. KEPT -> the candidate (`dspark-iq2xxs-m2-default.patch`, variant A) becomes the 17th backend patch after the
  round-25 patch and the standing M2 Air number becomes that job's measured `defaults` mean, labelled a lower bound; REVERT
  on an H1 fail on a valid job; nothing committed or pushed either way. Full text: '## Round 26 ' in Part A of
  record/FLEET.md (fully read 04:15Z).
- Round 29 step 1 gate (two readings fixed before any result): both check cells (KV 3072 and KV 8192, batch 8) clean
  (a cell line present, noise spread under 10 %, not dropped, no configuration at 0); a cell printed `=> baseline` is
  clean and its fastest setting is the smallest of its nine times. PASS when the fastest setting is at least 15 % faster
  than the setting the device uses today, on both cells. Invalid -> ONE re-run; invalid again -> the device drops out.
  A clean sweep failing the gate closes the lever for that chip generation. Code only after a PASS and only after the
  final verdicts of rounds 26 and 27. Read the round-29 section of Part A before deciding.
- Round 27 (after the round-26 final verdict): re-test the candidate rejected in round 24 on both M5 Pros; its patch is
  `dspark-iq4-m5-default.patch` (in bundle `98b1f380acf0`); local build and correctness run on the local M5 Max first.

## 8. Plan, in order

1. When `job_3cs4yv30meqxq4m` ends: copy its log, `reduce.py --write`, apply the round-29 gate, record in FLEET.md Part B
   and the ledger, update `verdicts.json` if something changes.
2. DONE 2026-12-10T04:49Z: `job_9sw57h37z32qbe7` (the round-26 re-run) ended VALID and the verdict is **KEPT** - the
   `ru_oh` gate_up kernel is the M2 default in code (the 17th backend patch, after the round-25 patch); the standing M2 Air
   number is 14.886 tok/s (a lower bound); H2 rejected. Recorded in Part B of record/FLEET.md, the ledger,
   `verdicts.json`, the lab table, MLflow (run 13b0f170b6074ffa8aea71e19fdeeaa6) and gbrain (fact #1346).
3. UNBLOCKED (the round-26 verdict is final). Round 27 (needs the working copy: apply the kept stack of bundle
   `288942f0b222` + the 17th patch in `worktree/`, then the candidate).
   Progress 05:33Z: the candidate is RE-BASED (sha256 prefix `579b97dc0442`, `recovery-src/r27-candidate/`; the r24 file
   `0bcf0b685b7a` does not apply because r25 provides the dev parameter); the worktree stands at `ebd048c8` (the fleet jobs'
   checkout; llama.cpp pin `5bacb7c8`; queue tip `a084485a`) - NOT at bc348d14 (pin `918fe468` breaks the stack patches);
   all 21 stack patches verified; a local build-only run + the model fetch are running in the background
   (`recovery-src/r27-local/`). NEXT: the local correctness run, then the r27 harness/bundle + specs (m5pro-a, m5pro-b,
   m1ultra control) and one submit each.
   Progress 06:56Z: build-only DONE (bin-old + bin-new, candidate applies and compiles, binaries differ, rpath OK); both
   GGUFs fetched with matching sha256; the local CORRECTNESS RUN is running in the background (arms: old + defaults +
   `stock:GGML_METAL_MUL_MV_ID_NSG=2`, ARM_REPS=1 REPS=1, settle skipped for the local check; log
   `recovery-src/r27-local/correctness.log`). Checks: defaults prints `_r8 nsg=1 nr0=8`, NSG=2 prints `nsg=2 nr0=2`, ids
   `280359ac9279c7e0`. Then: the r27 bundle (base 17 incl. m2-default) + specs for the three devices.
   Progress 09:55Z: the local correctness run PASSED (run 5, `recovery-src/r27-local/correctness5.log`, done 09:41:24Z,
   failed arms 0; `_r8 nsg=1 nr0=8` in every defaults run, `nsg=2 nr0=2` in every stock run, ids identical; runs 1-4
   failed on local tooling gaps only; Part B 09:52:07Z + ledger + gbrain #1348). The bundle `8f4a1385f678` and the
   three specs were built by `tools/make_r27.py` (specs = the r24 specs of the same nodes with only the candidate, the
   arms and the bundle changed, validated line by line; the harness carries the r26 patch as the 17th base patch, so
   `old` = the standing 17-patch stack) and submitted ONCE each: m5pro-a `job_j76qky2q7ktmtj6` (running since
   09:53:59Z), m5pro-b `job_3yhjk7x41fa0a7r` (running since 09:54:06Z), m1ultra `job_nd8g9yykmr8d65w` (queued since
   09:53:57Z; a first submit attempt failed on the request format - the spec must be wrapped in a `spec` key - and
   created nothing; the lab shows exactly three fleet-r27 jobs). NEXT: the close-out when they end (jobs_status +
   save_logs + reduce.py --write + the r27 rule as written + verdicts.json/table.py/mlflow/gbrain/notes).
   Close-out tooling (10:04Z): `tools/r27_verdict.py` applies the round-27 rule AS WRITTEN to the three result
   files + logs (V1, V2 pairs 2-6, H1 on both M5 Pros, H2/H3 on the M1 Ultra, the fallback, the decision); it is
   self-tested against the recorded round-24/26 numbers - all OK (+1.99/0.12, +2.16/0.20, V2 +1.82/0.07,
   +1.65/0.32, the r26 +0.348/0.638 and +8.855/0.766, and the r24 M1 Ultra defaults runs carry no `_r8` line);
   it prints the verdict and writes nothing - the recording (Part B/ledger/verdicts/table/MLflow/gbrain) is done
   by the close-out pass from its output.
   Prep facts (read 04:15Z, from the bundle harness `run_ab_m5pro15.sh` and the repo): the DSpark patches apply to the
   llama.cpp clone made by the repo's `scripts/prepare-llama.sh` (mode `pinned` = the commit in `llama_cpp/upstream.txt` =
   `918fe468dbaae80bcdaf975c1b368023f2578ead`, cloned to `.deps/llama.cpp` inside the checkout); the job harness runs that
   script in the skippy checkout, then applies patches with `git -C .deps/llama.cpp apply`. Kept-stack apply order = harness
   lines 129-144: series, widthlog, opprofile, fusionstats, chunking, unfused, classrun, fusion3d, widebin, slotorder,
   ctltanh, relbias, mixtail, convstore, iq2kernel-cgoh, iq2xxs-m1-default; then the 4 drafter patches in spec order
   (devtokens, devtokens-default, nologits, nologits-default), then the candidate. The round-27 candidate
   `dspark-iq4-m5-default.patch` is present in bundle `98b1f380acf0`. No local llama.cpp clone exists yet (the reboot took
   the old one); round 27 starts by running prepare-llama.sh in `worktree/`.
4. Round 29 step 2 and the in-situ A/B, per the rules (the M6 b fa_vec A/B is first in line after the M3 Ultra; it feeds
   the M6 target). The M6 climb (operator target 100 tok/s, set 2026-12-10T05:12Z): round-30+ M6 rounds are pre-registered
   per the standing method when their turn comes; the trail is `record/decision-trail-m6-100tps.tsv`; if the pre-registered
   space runs out below 100 tok/s, the remaining levers are operator decisions (the fork's graph-level ops, deeper drafting,
   ternary/Q2_0 experts).
5. Mirror every result to gbrain (entity `projects/skippy-inkling2-apple-silicon-performance`).
6. Keep the heartbeat alive: create the successor before expiry, verify it, delete the old one.

## 9. Standing rules

Never submit a job twice. Never wait for a job in a sleep loop. Nothing committed or pushed; the main checkout
/Users/jdumay/code/skippy is untouched (reading is fine; `worktree/` is an independent clone). Never print a spec's env or
any key. No guard runs on the M2 Air. The M6 a co-tenant is not touched and the M6 a is not used for measurement.
"You don't monitor ci. Move on." Record timestamps equal the real write time. A pre-registered rule is applied as
written. A measured number comes only from a job log. End every pass with "next: X - continuing unless redirected" and
never ask whether to continue. Say "reduce the log to a result file", not "distil".

## 10. Pass log (newest last)

- 2026-12-10T03:12Z reboot found; durable location created; raw-log copy started.
- 2026-12-10T03:17Z 42 job logs copied; job ids found on the gbrain mirror page.
- 2026-12-10T03:35Z 42 result files rebuilt from the logs and checked against the recovered text (14 of 14 OK).
- 2026-12-10T03:37Z record/FLEET.md, the ledger and LAB-TABLE.md written; heartbeat 04c45d61 active (9417718d deleted).
- 2026-12-10T03:39Z 9 patch bundles and 44 job definitions recovered; 03:40Z working copy recreated (`worktree/`).
- 2026-12-10T03:46:05Z pass: both jobs still in flight (round-26 re-run running since 02:11:37Z; round-29 sweep queued since 02:14:19Z behind another user's job on macstudio-4f19n3, node online); nothing to reduce; heartbeat 04c45d61 active until 10:12:28Z.
- 2026-12-10T04:02:57Z pass: MLflow mirror done at the operator's request: 41 runs in experiment skippy-inkling2-fleet-hillclimb (tags/params/metrics/artifacts; read-back and spot check OK, one orphan deleted); tool tools/mlflow_export.py; jobs unchanged (round-26 re-run running, round-29 sweep queued).
- 2026-12-10T04:24:39Z pass: both jobs still in flight (round-26 re-run job_9sw57h37z32qbe7 running since 02:11:37Z, not ended; round-29 sweep job_3cs4yv30meqxq4m still queued behind another user's job) - nothing to reduce; round-26 pre-registration fully read and condensed into section 7 (V2 = pairs 2-6 only, within 2.5 % of +1.51 % and se <= 1.5 %; fallback = H1 with every decision pair >= +2.0 %, se <= 2.0 %, arm spread <= 12 %, H2 never read on an invalid job; KEPT = the 17th backend patch after the round-25 patch); round-27 prep facts added to section 8 (pin 918fe468, patch orders, candidate patch in bundle 98b1f380acf0).
- 2026-12-10T04:51:00Z pass: ROUND 26 CLOSED - the re-run job_9sw57h37z32qbe7 succeeded 04:28:39Z; log copied and reduced to fleet-r26-m2air-rerun.json; as-written rule applied: V2 (pairs 2-6) +0.348 % se 0.638 % -> VALID; H1 defaults vs stock +8.855 % (se 0.766 %, 6/6, robust +8.895 %) -> KEPT (dspark-iq2xxs-m2-default.patch = the 17th backend patch after the round-25 patch); H2 off vs defaults -1.033 % -> REJECTED; standing M2 Air number 14.886 tok/s (a lower bound, machine busy throughout); recorded in Part B + ledger + verdicts.json + lab table + MLflow (13b0f170b6074ffa8aea71e19fdeeaa6) + gbrain (fact #1346); round 27 UNBLOCKED, prepare-llama clone started in worktree; round-29 sweep job_3cs4yv30meqxq4m still queued.
- 2026-12-10T05:15:34Z pass (operator message 05:12Z): M6 target set - 100 tok/s on the fixed protocol for the M6 b macmini-2x4jx1 (M6 a off-limits per standing rules); +38.3 % from the standing 72.278, 81.3 % of the 123 ceiling; recorded in FLEET.md Part B (05:15:04Z), the ledger, the climb trail record/decision-trail-m6-100tps.tsv, and gbrain fact #1347; the pre-registered path (round 27 -> round 29 step 2 with the M6 b fa_vec A/B) feeds it; the M2 Air clean-row job still holds for the operator's quiet-window decision; round-27 candidate re-base was in progress when the operator messages arrived.
- 2026-12-10T05:33:59Z pass: round-27 candidate RE-BASED per the pre-registered rule - sha256 prefix 579b97dc0442 (+14/-1, one file; the r24 measured file 0bcf0b685b7a does not apply on the post-r26 stack because the r25 patch provides the dev parameter); it applies cleanly on the 21-patch stack; base discovery recorded: the fleet jobs run skippy at ebd048c8 (llama.cpp pin 5bacb7c8), not bc348d14 (918fe468) - the worktree now matches the lab; local build-only run and the model fetch running in the background (recovery-src/r27-local/); round-29 sweep still queued (node busy, not ours to fix); Part B entry 05:33:40Z + ledger line; the M2 Air clean-row job still holds for the operator's quiet-window decision; the M6 target (100 tok/s) is recorded.
- 2026-12-10T07:15:26Z pass (covers 05:45Z and 06:56Z): the 05:45Z checks found the build-only run DONE (bin-old + bin-new built, the re-based candidate dspark-iq4-m5-default.patch applied and compiled, the binaries differ, rpath OK) and the model fetch DONE with both sha256 matching; the local CORRECTNESS RUN launched at 06:56Z in the background (arms old + defaults + stock:GGML_METAL_MUL_MV_ID_NSG=2, ARM_REPS=1 REPS=1, settle skipped - build and correctness only, its tokens/s never count; log recovery-src/r27-local/correctness.log); round-29 sweep still queued (node busy, not ours to fix); the M2 Air clean-row job still holds for the operator's quiet-window decision; the M6 target (100 tok/s) is active.
- 2026-12-10T09:27:59Z pass (covers 08:54Z + 09:26Z, fleet-watch-15): correctness run 3 diagnosed - the servers ran and printed the expected proof lines (the stock arm's iq4_nl nsg=2 nr0=2 reference line on the M5 Max; cg_oh iq2xxs default) but every bench failed on a missing work file: bench_dspark.py reads the archive prompt from $WORK/archive.txt, which was not in the copied bundle files; archive.txt now copied (the local machine also carried a heavy background load, irrelevant to correctness); run 4 relaunched from a fully clean tree with all companion files present; heartbeat succession recorded (04c45d61 -> 3d6db0a3, Part B 09:27:51Z + ledger); round-29 sweep still queued.
- 2026-12-10T09:55:58Z pass (covers the operator 'status?' at 09:38Z): round-27 local correctness run 5 PASSED (done 09:41:24Z, failed arms 0; the _r8 nsg=1 nr0=8 line in every defaults run, nsg=2 nr0=2 in every stock run, ids 280359ac9279c7e0 everywhere); round 27 SUBMITTED once each - bundle 8f4a1385f678, m5pro-a job_j76qky2q7ktmtj6 running, m5pro-b job_3yhjk7x41fa0a7r running, m1ultra job_nd8g9yykmr8d65w queued; r29 sweep still queued on the busy M3 Ultra node; M2 Air clean-row still held for the operator quiet window; heartbeat fleet-watch-15 (3d6db0a3) active, expires 14:30:28Z
- 2026-12-10T10:05:20Z pass (10:00Z, fleet-watch-15): the three r27 jobs are in flight (m5pro-a job_j76qky2q7ktmtj6 running since 09:53:59Z, m5pro-b job_3yhjk7x41fa0a7r running since 09:54:06Z, m1ultra job_nd8g9yykmr8d65w queued; ~55 min per M5 Pro job, ~75 min on the M1 Ultra expected) - nothing to close yet; the r29 sweep job_3cs4yv30meqxq4m is still queued on the busy M3 Ultra node; close-out tooling written and self-tested (tools/r27_verdict.py - applies the round-27 rule as written, reproduces the recorded r24/r26 numbers exactly); the M2 Air clean-row job still holds for the operator quiet window; heartbeat fleet-watch-15 active until 14:30:28Z (successor created before expiry)
- 2026-12-10T10:16:10Z pass (10:15Z, fleet-watch-15): the three r27 jobs in flight (m5pro-a + m5pro-b running ~21 min in, the m1ultra control still queued, the r29 sweep still queued on the busy M3 Ultra node); nothing to close yet; close-out plumbing readied: the 3 new job ids appended to recovery-src/job-ids-from-page.json (44 -> 47) and fleet-jobs-all.json refreshed, so save_logs.sh + reduce.py + r27_verdict.py see the r27 jobs the moment they end; the M2 Air clean-row job still holds for the operator quiet window
