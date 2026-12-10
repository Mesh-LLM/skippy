# Fleet hill climb — state file (durable copy; survives a reboot)

Every pass reads this file FIRST, then acts, then updates sections 5, 6 and 10.
Written 2026-12-10T03:41Z by the fleet agent after the rebuild. /tmp is emptied when this Mac restarts: never keep the
only copy of anything there.

## 1. The goal (unchanged)

Make Skippy run the Q4 Inkling 2 Mini faster on every Apple Silicon device in the lab, and prove each gain by measuring
it on that device. Method: one change per round; the same model run on the real device with and without the change,
interleaved, several repetitions; clearly faster -> keep; not faster -> revert; nothing is committed or pushed.
One exception, by operator directive (2026-12-10T10:19Z "Sync everything with main and bench on all rows"): the
campaign's record and its fourteen queue entries are pushed on the review branch `inkling2-fleet-sync`; nothing is
merged to main and no PR is opened without the operator's word.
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
| working copy | `worktree/` (an independent clone of the repo at `ebd048c8` = the fleet jobs' checkout, llama.cpp pin `5bacb7c8`; `.deps/llama.cpp` prepared with the campaign queue; models in `worktree/target/inkling2-ab/models/`) | `/Users/jdumay/code/skippy` (read only) | `git status` clean |
| sync worktree | `sync-main/` (a git worktree of `/Users/jdumay/code/skippy` on branch `inkling2-fleet-sync`, pushed to `origin`; `.deps/` is ignored) | main `3cd73430` | `git status` clean except the port evidence added at the next commit |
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
- `pass_note.py "<pass log line>" "<note>"`: refreshes the 'state read' time of section 5, appends the pass log line
  to section 10 and appends the note to BOTH `/tmp/fleet-heartbeat-id.txt` and `/tmp/m5pro-heartbeat-id.txt`.
- `make_sync_bench.py [--write]`: builds the round-30 bundle (`e2416e016c21`) and the six specs from the r27 specs; asserts
  that the 14 campaign queue entries + 14 bundle patches give tree `07e94090` on main's prepared tree (dry run by default).
- `submit_r30.py [--remaining]`: submits the round-30 specs, ONE job per device, never twice (reads/writes
  `recovery-src/r30-submit.json`; `jy submit` prints TWO lines: `job  <id>` then `status  <state>`).
- `r27_verdict.py`: the round-27 rule as written over the result files + logs (prints the verdict, writes nothing).
- `submit_r29_sweeps.py [--write] [--remaining]`: derives and submits the four remaining round-29 sweeps (the recorded M3 Ultra
  sweep spec with only name / candidate / node hardware flag / target node changed), once each; record
  `recovery-src/r29-sweep-submit.json`. `reduce.py` `table_cfg` (the table configuration at the fleet point, per GPU family):
  7 (1, 4), 8 (2, 4), 9 (1, 4), 10 (1, 4), 11+ (1, 1) - corrected 11:17Z before any family-10 result was read.
- `r27_closeout_m5pro.py [--write]`: builds the round-27 Part B entry from the result files and records it.
- `r30_verdict.py [<device>...]`: the round-30 rule AS WRITTEN (section 7), per device - proof lines, V1-V4, H0/H1/H2, the
  decision and the main-pin block (prints only; finds a device's `jy rerun` by itself). `--selftest` passed 11:11Z on cases
  built from the recorded round-27 job (KEPT / NEUTRAL / REVERT / each invalidity / the busy label).
- One-off job ids: `/usr/bin/python3 -c "import sys; sys.path.insert(0,'tools'); import jobs_status; print(jobs_status.one('<id>'))"`
  (prints id, name, status, times, machine only).
- PATH for `jy`: `export PATH=/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH`.
- Ledger entries are appended as one JSON line each: `{"id": "fleet-rNN", "status": "...", "note_utc": "<write time>",
  "device": "...", "jobs": "...", "context": "..."}`; the note time must equal the real write time.

## 5. Jobs (state read 2026-12-10T11:56:56Z)

In flight (read 2026-12-10T11:56:56Z; status only, never a wait):

| job | what | device | state |
|---|---|---|---|
| job_nap455jbe5y0r9v | round 30: the sync bench (`old` = main, `sync` = main + 14 queue entries + 14 bundle patches) | M2 Air `macbookair-jxgfd4` | running since 10:55:41Z (submitted under the directive; labelled by its load record) |
| job_mprpaa8cjysfs9a | round 30 | M1 Ultra `macstudio-2l0352` | queued since 10:55:39Z (behind the round-27 control; the node has taken no fleet job since 09:53Z) |
| job_8zgegqrdxas5g8m | round 30 | M3 Ultra `macstudio-4f19n3` | queued since 10:55:43Z (a busy node; not ours to fix) |
| job_nd8g9yykmr8d65w | round 27 control (H2, H3) - EVIDENCE ONLY, the round is already REVERTED | M1 Ultra `macstudio-2l0352` | queued since 09:53:57Z |
| job_wq1wqszk9vg3kdd | round 29 step 1: attention-kernel setting sweep | M1 Ultra `macstudio-2l0352` | queued since 11:16:46Z |
| job_eqd228pm0endsy5 | round 29 step 1 sweep | M2 Air `macbookair-jxgfd4` | queued since 11:16:48Z (behind the round-30 job; not the clean-row re-measure) |

Closed since the previous table:
- **Round 30, three of six devices (all three jobs VALID; verdicts recorded 11:45:15Z by the rule AS WRITTEN):** M5 Pro A
  `job_n4n2yjk1ntsr73v` (ended 11:31:30Z), M5 Pro B `job_cqd59r32ehwxtpm` (11:32:33Z), M6 b `job_pqsfb18khtaszzr` (11:34:44Z). M6 b
  **KEPT** (`sync` against `main` +7.425 %, se 0.060 %, 6 of 6); M5 Pro A **REVERT** (+14.945 %, se 0.788 %, 6 of 6) and M5 Pro B
  **REVERT** (+16.294 %, se 0.721 %, 6 of 6) - the label rests on the standard-error clause of H2 alone: FLAGGED to the operator
  (section 8, item 2). Result files `fleet-r30-m5pro-a.json`, `fleet-r30-m5pro-b.json`, `fleet-r30-m6b.json`; MLflow runs
  `45d92ef1a9a8491fa8d73a3132d559e0`, `2658a3a9b28d4226902540e5fe1ad2b7`, `6ec71e5c815f400583301b862dbab330`; gbrain #1355-#1357.
- **Round 29 step 1, both M5 Pro nodes:** `job_nngn05ght82x1r9` (ended 11:38:15Z) and `job_rhyhwa5v9kzyfcf` (11:39:24Z): clean
  sweeps, **G1_PASS** on GPU family 10 (recorded 11:51:24Z; `fleet-r29-tune-m5pro-a.json` / `-m5pro-b.json`; MLflow
  `c452863b02264fbd8b78625950782e7a` / `2013ed400a1a4cccb5355ca2e1a834c5`; gbrain #1358, #1359).
- Still open from earlier: the round-27 control above. All other fleet jobs ended; their logs are copied and their result files reduced
  (51 in `record/results/`; 50 MLflow runs - `fork-ablation-036fa842fe7f.json` carries no metric and has none). The M2 Air round-30
  job has run 61 minutes at the last read (the three others took 37 minutes; the M2 Air is the slowest node).

## 6. Lab table (standing block refreshed 2026-12-10T11:45:15Z from record/LAB-TABLE.md; the main-pin block was added then)

Tokens per second on the fixed test (4000-token context, 64 tokens generated, draft depth 7). Start = round 18 robust mean;
now = mean of 6 runs of the standing arm. The standing numbers are the full kept stack on the OLD base (skippy `ebd048c8`,
llama.cpp pin `5bacb7c8`); they did not change in round 30.

| Device | Start | Now | Change | Share of ceiling | Status |
|---|---:|---:|---:|---:|---|
| M1 Ultra | 68.83 | 71.73 | +4.2 % | 12.8 % of 560 | gain kept (round 25) |
| M2 Air | 15.07 | 14.89 | -1.2 % | 22.6 % of 66 | gain kept (round 26); the number is a lower bound |
| M3 Ultra | 153.29 | 152.99 | -0.2 % | 24.7 % of 620 | flat |
| M5 Pro A | 106.11 | 105.94 | -0.2 % | 47.9 % of 221 | flat; round 27 REVERTED (the standard-error clause failed on node B) |
| M5 Pro B | 105.49 | 105.45 | -0.0 % | 47.7 % of 221 | flat; round 27 REVERTED |
| M6 a | 71.74 | – | – | 58 % of 124 | not measured since the start (off-limits) |
| M6 b | 71.88 | 72.28 | +0.5 % | 58.8 % of 123 | small gain kept (round 22); TARGET 100 tok/s (+38.3 % needed) |

**Main's pin - the sync bench (round 30), three of six devices** (llama.cpp `918fe468`, skippy `db181d1a`; `main` = main as it
stands, `main + ported` = the same plus the fourteen campaign queue entries and the fourteen portable patches; one job per device):

| Device | main | main + ported | ported against main (paired mean, se, pairs) | Standing number (old base, full stack) | main against the standing number (cross-pin) | main + ported against the standing number | Decision by the rule as written |
|---|---:|---:|---|---:|---:|---:|---|
| M5 Pro A | 82.783 | 95.151 | +14.945 % (se 0.788 %, 6 of 6) | 105.938 | -21.86 % | -10.18 % | REVERT (the standard-error clause alone; flagged to the operator) |
| M5 Pro B | 82.257 | 95.659 | +16.294 % (se 0.721 %, 6 of 6) | 105.453 | -22.00 % | -9.29 % | REVERT (the standard-error clause alone; flagged to the operator) |
| M6 b | 57.574 | 61.848 | +7.425 % (se 0.060 %, 6 of 6) | 72.278 | -20.34 % | -14.43 % | KEPT |

Reading (measured, three devices): main as it stands is about a fifth slower than the old base with the full stack on these
devices; the ported set recovers 11.4 to 13.4 points of that on the two M5 Pros and 6.6 on the M6 b, and stays 9.3 % to 14.4 %
below the standing numbers. Not read yet: the M2 Air (running), the M1 Ultra and the M3 Ultra (queued).

Round 29 lead (measured on the kernel alone, NOT in the full model): the flash-attention vec setting at the verify point.
Step 1 so far: M6 b G1_PASS (family 11: baseline (1, 1), best (2, 4) +81 % / +84 %); M5 Pro A G1_PASS (family 10: the table's
(1, 4) against best (2, 4) +26.9 % / +25.9 %, noise 1.3 % / 1.4 %); M5 Pro B G1_PASS (family 10: +27.8 % / +29.4 % ((4, 4);
(2, 4) +26.75 %), noise 0.6 % / 1.3 %); M3 Ultra G1_CLOSED (family 9: its (1, 4) is already the fastest). Attention is about
10 % of a step on the M5 Pro and 13 % on the M6 (round 18 command profile), so the whole-model gain is a few percent at most
(inference). The M1 Ultra and M2 Air sweeps are queued.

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
  Readings fixed in Part A: both cells (KV 3072 and KV 8192, batch 8) must be clean; the table configuration at the fleet point
  per family is 7 (1, 4), 8 (2, 4), 9 (1, 4), 10 (1, 4) by its EXACT row, 11+ (1, 1) - `reduce.py` `table_cfg` corrected
  11:17Z; a cell printed `=> baseline` is still a measurement; invalid (no family line, a gate cell dropped or noise >= 10 %,
  no `favec rc=0`) -> ONE `jy rerun`; invalid twice -> the device drops out, the lever stays open. RESULTS: M6 b G1_PASS
  (`job_pcya51xp41nqvwr`); M3 Ultra G1_CLOSED (`job_3cs4yv30meqxq4m`, 11:14:07Z); M5 Pro A and M5 Pro B G1_PASS (11:51:24Z). In flight:
  the M1 Ultra and M2 Air sweeps of section 5 (the full results are in the two bullets at the end of this section).
- Round 27 (after the round-26 final verdict): re-test the candidate rejected in round 24 on both M5 Pros; its patch is
  `dspark-iq4-m5-default.patch` (in bundle `98b1f380acf0`); local build and correctness run on the local M5 Max first.
- Round 27 RESULT (verdict 2026-12-10T10:47:21Z, both jobs valid): H1 `defaults` against `stock` - node A +1.952 %
  (se 0.113 %, 6 of 6, robust +1.951 %) HOLDS; node B +2.163 % (se 0.448 %, 6 of 6, robust +2.160 %) FAILS the se <= 0.3 %
  clause -> REVERT. Stock means of this round: A 104.778, B 103.247. Cause: a within-job downward drift of about 4 % on every
  arm of node B (pair 2 lifts the se). The M1 Ultra control `job_nd8g9yykmr8d65w` is EVIDENCE ONLY when it ends (an H3 that
  holds is a candidate for a later round).
- Round 30 - the sync bench (pre-registered 2026-12-10T10:53:45Z; full text '## Round 30' in Part A of record/FLEET.md;
  apply AS WRITTEN): one job per device; arms `old` (main as it stands at `db181d1a`, pin `918fe468`, main's queue) and
  `sync` (the same + 14 campaign queue entries + 14 bundle patches). PROOF: every `sync` run prints `IQ2XXS_MV_TUNING` and
  `MUL_MV_ID_TUNING` (the KNOBPROOF block), the `old` runs print none; a `sync` run without its proof line invalidates the
  job. V1: `ab rc=0`, the binaries differ, one record per run, 12 timed records. V2: all runs of a job share ONE ids value
  (it need not equal `280359ac9279c7e0` on this pin; a different value is reported with `draft_n` / `draft_n_accepted`; two
  values -> invalid). V3: the settle record and the loads at both ends are part of the result; a settle that gave up ->
  "lower bound (node busy)". V4: each arm's spread <= 12 %, otherwise invalid for the decision. Invalid -> ONE `jy rerun`,
  same rules; invalid twice -> UNDECIDED. H0: the `old` mean is the device's MAIN REFERENCE on the new pin, no threshold
  (`old / standing - 1` is a cross-pin difference, never a lever). H1: `sync` against `old`, pairs 1-6: paired mean >=
  +1.0 %, se <= 0.3 %, >= 5 of 6 pairs, robust gain >= +1.0 %. H2: paired mean > -0.5 % with se <= 0.3 %. KEPT (H1 and H2
  on a valid job) -> the 28 entries are proposed for `llama_cpp/patches` for that generation; NEUTRAL (H2 only) -> proposed
  as build inputs only; REVERT (H2 fails on a valid job) -> not proposed, the next round splits the set (instrumentation,
  fusions, kernel and defaults); UNDECIDED -> nothing. Decision per device; the lab table gains a main-pin block (`main` =
  the `old` mean, `main + ported` = the `sync` mean); the standing numbers do NOT change this round.

- Round 30 RESULTS (first three devices; all three jobs valid; verdicts 2026-12-10T11:45:15Z by the rule AS WRITTEN): M6 b KEPT
  (`sync` against `main` +7.425 %, se 0.060 %, 6 of 6, robust +7.423 %; the main reference on the new pin is the `sync` mean 61.848).
  M5 Pro A REVERT (+14.945 %, se 0.788 %, 6 of 6, robust +14.940 %) and M5 Pro B REVERT (+16.294 %, se 0.721 %, 6 of 6, robust
  +16.293 %): on both nodes the paired mean is positive on every pair; H1 is not met and H2 fails because the standard error is above
  0.3 % - that clause alone decides. The label is recorded as the rule gives it and FLAGGED to the operator (section 8, item 2);
  "the next round splits the set" is NOT started until the operator has answered. H0 main references on the new pin: 82.783, 82.257,
  61.848; cross-pin differences against the standing numbers -21.857 %, -21.997 %, -20.344 %. `sync` drifted down about 3 % within
  the job on M5 Pro A (pairs 1-2 +16.3 % / +18.3 %, pairs 3-6 about +13.7-13.9 %) and the se on node B comes from one low pair
  (+12.97 %); the smallest pair of the three devices is +12.97 %. Not read yet: M2 Air, M1 Ultra, M3 Ultra.
- Round 29 step 1 RESULTS: M6 b G1_PASS (family 11, `job_pcya51xp41nqvwr`); M3 Ultra G1_CLOSED (family 9, `job_3cs4yv30meqxq4m`,
  11:14:07Z); M5 Pro A G1_PASS (family 10, `job_nngn05ght82x1r9`: (2, 4) +26.868 % / +25.850 % on the kernel, noise 1.3 % / 1.4 %) and
  M5 Pro B G1_PASS (`job_rhyhwa5v9kzyfcf`: (2, 4) +27.822 %; (4, 4) +29.385 % with (2, 4) at +26.75 %, noise 0.6 % / 1.3 %); both
  clean (36 cells, 0 dropped, noise at most 4.5 %, `favec rc=0`); candidate (2, 4) on both nodes (11:51:24Z). Table facts read in
  `ggml-metal-tuning.cpp` at `a084485ad` (11:50Z): family 10 has the exact row (1, 4) for (q4_0, 128, 128) at the bucket (KV 2,
  batch 4) and the batch default (2, 4); KV 3072 is bucket 1 and falls to that default there. The same file is BYTE-IDENTICAL on
  main's prepared tree `9c7bb40d` (diff empty, 11:53Z) and has no row for family 11 or later: the lever exists unchanged on the new
  pin. In flight: the M1 Ultra and M2 Air sweeps.

## 8. Plan, in order

0. ACTIVE - operator directive 2026-12-10T10:19Z "Sync everything with main and bench on all rows" (after "Do it" at 10:18Z).
   - SYNC (pushed; tip `6c4a8f7d` at 11:04Z, refreshed in the pass of 11:30Z - see the pass log): branch `origin/inkling2-fleet-sync`
     = main `3cd73430` (#400) + `db181d1a` (the fleet record: README, RECOVERY-STATE.md snapshot, record/, tools/, job-logs/, bundle
     `8f4a1385f678`, port-to-main evidence; NO build input change) + `62804a28` (the fourteen campaign queue entries byte-identical to
     `bc348d14`, renumbered past main's queue: core 0089-metal-fuse-row-l2-clip-chains ... 0099-metal-soa-read-path-for-repacked-iq4-nl-experts;
     model_support 0033-models-batch-inkling2-ctrl-gf, 0034-models-batch-inkling2-attn-projections,
     0035-models-repack-inkling2-iq4-nl-experts-for-the-soa-gemv; + series). The merged queue prepares cleanly (`prepare-llama.sh
     pinned` -> tip `41900c97`, rc 0, no conflicts).
   - NOTHING merged, NO PR opened. PR #362 (the parity branch `bc348d14`, 96 commits, CONFLICTING with main, it deletes main's skills)
     stays the operator's review; only its fourteen queue entries and the two lab scripts (`job/read_bundle.sh`,
     `scripts/bootstrap_tools.sh`) were carried.
   - KEY FINDING: every fleet number stands on skippy `ebd048c8` (branch `inkling2-dspark-parity`, llama.cpp pin `5bacb7c8`, the
     campaign queue), which is NOT an ancestor of main. Main's pin is `918fe468` (201 upstream commits further, with upstream's own
     Inkling 2 DSpark support #32218 = `33aeb17f8`, fewer ops in mix()/control() = `abca69200`, etc.); main also gained 28 queue entries
     the fleet base lacks. The kept stack = 17 backend + 4 drafter bundle patches on that base.
   - PORT INVENTORY (the 21 bundle patches, cumulative, harness order): on the CAMPAIGN QUEUE's tree (pin `918fe468` + the 14 entries,
     prepared tip `82835d3e`) 14 APPLY (opprofile fusionstats chunking unfused classrun fusion3d widebin ctltanh relbias mixtail
     convstore iq2kernel-cgoh iq2xxs-m1-default iq2xxs-m2-default); 3 CONFLICT (`dspark-series` 20 hunks: speculative.cpp 10,
     llama-arch.cpp 2, arch.h 1, batch 1, context 1, hparams 1, model.h 1, inkling2-loop.cpp 3; `slotorder` 13 hunks in
     llama-graph.cpp; `widthlog` 1 hunk); 4 REJECT (`devtokens`, `devtokens-default`, `nologits`, `nologits-default`: they need
     `src/models/inkling2-dspark.cpp`, a 285-line file that `dspark-series` creates - the fleet's own draft graph against upstream's
     #32218 design). On main's queue ALONE 9 apply and `iq2kernel-cgoh` + the two defaults do NOT compile (`suffix_buf` in mul_mv_id
     comes from the 0098 tuning-knobs entry) - so the 14 entries come first. generated/ is byte-identical between main and the parity
     branch (83 entries).
   - EQUIVALENCE (asserted by `tools/make_sync_bench.py`): tree(`62804a28` queue + 14 bundle patches) = tree(main's prepared tree
     `9c7bb40d` + the 14 entries applied by the harness in order + 14 bundle patches) = `07e94090`.
   - PLACES: `sync-main/` = git worktree of `/Users/jdumay/code/skippy` on branch `inkling2-fleet-sync` (`.deps/` ignored);
     `sync-local/` = the local check (`run.sh`, `correctness.log`: PASSED 10:54:16Z). The first bundle `f280e5058822` (9 patches) did
     not compile and was superseded, never submitted (specs in `recovery-src/specs/superseded/`).
   - ROUND 30 pre-registered (Part A 10:53:45Z) and six jobs submitted ONCE each (10:54-10:55Z): section 5. Three devices decided
     (section 7), three to come.
1. ROUND 30 CLOSE-OUT of the remaining three when their jobs end (M2 Air running; M1 Ultra behind the round-27 control; M3 Ultra on a
   busy node): `jobs_status.py` -> `save_logs.sh` -> `reduce.py --write <job id>` and, in the SAME step,
   `mlflow_export.py --write fleet-r30-<dev>.json` -> `tools/r30_verdict.py <dev>` (section 7, AS WRITTEN) ->
   `tools/r30_closeout.py <dev> --write` (Part B entry, ledger line, `verdicts.json` main_pin, lab table) -> gbrain fact ->
   state file + `pass_note.py`. Invalid -> ONE `jy rerun <job id>`; invalid twice -> UNDECIDED.
2. OPERATOR DECISION - FLAGGED 11:45Z, NOT decided by the agent: the round-30 rule as written labels the M5 Pros REVERT on a
   +14.945 % / +16.294 % gain (6 of 6 pairs each) because H2 asks for a standard error of at most 0.3 % - a clause written for effects
   near 1 %. Until the operator answers: the label stands in the record as written; NOTHING is split; the sync branch is neither
   merged nor opened as a pull request (it stays the operator's review); no reading under another rule is made by the agent. The
   operator's options: (a) let the label stand and order the split; (b) decide, as the operator's own decision (not a rule outcome),
   that the ported set is proposed for the M5 Pro generation; (c) order a new pre-registered reading. Belongs to the same decision:
   main as it stands is 20-22 % slower than the old base with the full stack on the three devices measured and main + the ported set is
   still 9-14 % below it - whether the campaign moves to main's pin, and when the remaining port (item 4) runs, is the operator's call.
3. Round 29 step 2 - PRE-REGISTER FIRST (a Part A entry before any code), then build: one backend patch = (a) the exact table row at
   the bucket (KV 2, batch 4) for (q4_0, 128, 128) carrying (2, 4) for family 10 (its exact row changes from (1, 4)) and family 11 (a
   new row; today it has none and takes the baseline (1, 1)); (b) the measurement switch `GGML_METAL_FA_VEC_CFG=<Q>,<NE>` with the
   proof line `FA_VEC_CFG q=<Q> ne=<NE>`. Built on the kept stack as it stands (old base `ebd048c8` + the 21 patches), where the
   sweeps ran and where the V2 reference values come from; `ggml-metal-tuning.cpp` is byte-identical on main's prepared tree, so the
   row patch carries over unchanged. Local build and correctness run on the M5 Max first (never a measurement). Devices: M5 Pro A,
   M5 Pro B, M6 b. Arms: `old` | `defaults` | `table` | `alt`. Write into Part A, before the specs are generated, the V2 reference
   values: M6 b +1.79 % (rounds 22, 23, 28); M5 Pros: `stock` against `old` of their latest valid job (`fleet-r27-m5pro-b.json`:
   +1.31 %, se 0.379 %; `fleet-r27-m5pro-a.json`: to read before writing). The registered text of Part A 'Round 29' (steps 2-4,
   validity, decision rule) is applied as written; the new entry adds the concrete rows, the switch, the reference values and the specs.
4. THE REMAINING PORT, in later rounds, each pre-registered before any code: `dspark-series` (reconcile the fleet's
   `inkling2-dspark.cpp` draft graph with upstream #32218), `slotorder` (13 hunks), `widthlog`, `devtokens` / `nologits` + their
   defaults. The 14 bundle patches enter `llama_cpp/patches` only with a measured verdict; the native-recipe identity guards
   (crates/skippy-api/build.rs, crates/skippy-ffi/build.rs, scripts/native-manifest.py, scripts/lib/native_recipe.py) must stay
   consistent when queue entries land.
5. Round 27 control `job_nd8g9yykmr8d65w` (M1 Ultra) when it ends: fetch + reduce -> `fleet-r27-m1ultra.json`; `tools/r27_verdict.py`;
   record H2/H3 as EVIDENCE ONLY (the round is REVERTED).
6. Round 29 step 1: two sweeps left (section 5: M1 Ultra `job_wq1wqszk9vg3kdd`, M2 Air `job_eqd228pm0endsy5`) when each ends:
   `save_logs.sh` -> `reduce.py --write <job id>` + `mlflow_export.py --write fleet-r29-tune-<dev>.json` (same step) -> read the gate
   AS WRITTEN (section 7; `favec rc=0`, the named family, both gate cells clean, min gain >= 15) -> Part B + ledger + gbrain;
   INVALID -> ONE `jy rerun`.
7. Mirror every result to gbrain (entity `projects/skippy-inkling2-apple-silicon-performance`).
8. Keep the heartbeat alive: the active heartbeat is `c70ac5d2` "fleet-watch-15 (rounds 29-30 + the M6 climb)" (created 11:55:36Z,
   cron */15 UTC, maxRuns 12, expires 2026-12-10T14:55:36Z; `3d6db0a3` deleted). Create its successor before expiry, verify it via
   `~/.paseo/schedules/`, delete the old one.
9. After each close-out: refresh the review branch (copy record/, tools/, RECOVERY-STATE.md, the new job logs and the README into
   `sync-main/evals/inkling2-metal-hillclimb/fleet/`, scan the added files for credentials - names only -, commit, push
   `origin inkling2-fleet-sync`). The pull request only on the operator's word.

Closed, for the facts they carry:
- Round 26 CLOSED 04:49Z: KEPT (`ru_oh` gate_up = the M2 default in code, the 17th backend patch; the number is a lower bound).
- Round 27 CLOSED 10:47:21Z: REVERT by the standard-error clause on node B (candidate `579b97dc0442`, bundle `8f4a1385f678`;
  the r24 file does not apply after r25, the candidate was re-based). Facts kept: the job harness runs
  `scripts/prepare-llama.sh` (mode `pinned` = the commit in `llama_cpp/upstream.txt`, cloned to `.deps/llama.cpp`) and applies
  the DSpark patches with `git -C .deps/llama.cpp apply`; kept-stack order = harness lines 129-144 (series, widthlog,
  opprofile, fusionstats, chunking, unfused, classrun, fusion3d, widebin, slotorder, ctltanh, relbias, mixtail, convstore,
  iq2kernel-cgoh, iq2xxs-m1-default), then the 4 drafter patches (devtokens, devtokens-default, nologits, nologits-default),
  then the candidate; a bundle needs `archive.txt` beside `bench_dspark.py` (bench_dspark.py reads the prompt from
  `$WORK/archive.txt`).

## 9. Standing rules

Never submit a job twice. Never wait for a job in a sleep loop. Nothing is merged to main and no PR is opened without the
operator's word; the only push is the review branch `inkling2-fleet-sync` from the worktree `sync-main/` (operator directive
10:19Z). The main checkout /Users/jdumay/code/skippy is NOT touched: it stands on branch `inkling2-metal-hillclimb` with
SOMEONE'S UNCOMMITTED WORK (serving.rs, local.rs, multi_model.rs, skippy-cli, Cargo.lock, a skill file) - read only, never
stash, clean, checkout or commit there; `worktree/` is an independent clone and `sync-main/` a separate git worktree.
Never pipe `scripts/prepare-llama.sh` into `head` (SIGPIPE leaves the bare pin; write its output to a file). Never
print a spec's env or any key. No guard runs on the M2 Air. The M6 a co-tenant is not touched and the M6 a is not used for measurement.
"You don't monitor ci. Move on." Record timestamps equal the real write time. A pre-registered rule is applied as
written. A measured number comes only from a job log. End every pass with "next: X - continuing unless redirected" and
never ask whether to continue. Say "reduce the log to a result file", not "distil".

A self-test of a tool that writes never runs a writing helper against the real record: the helper runs from a patched copy
inside the temporary directory, and the real record, ledger, `verdicts.json` and lab table are hashed before and after the self-test
(rule of 11:44Z, after the incident disclosed in Part B). A percentage inside a string that is %-formatted is written `%%`.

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
- 2026-12-10T11:03:03Z pass (covers the operator 'Do it' 10:18Z + 'Sync everything with main and bench on all rows' 10:19Z): ROUND 27 CLOSED - REVERT by the rule as written (both M5 Pro jobs valid; H1 +1.952 % se 0.113 % on node A holds, +2.163 % se 0.448 % on node B fails the se <= 0.3 % clause; recorded 10:47:21Z in Part B + ledger + verdicts.json + lab table + MLflow (44 runs) + gbrain); SYNC DONE - branch origin/inkling2-fleet-sync pushed (db181d1a the fleet record, 62804a28 the fourteen campaign queue entries renumbered past main's queue; nothing merged, no PR opened, PR #362 stays the operator's review; equivalence tree 07e94090); ROUND 30 'the sync bench' pre-registered 10:53:45Z and six jobs submitted ONCE each (m5pro-a job_n4n2yjk1ntsr73v, m5pro-b job_cqd59r32ehwxtpm, m2air job_nap455jbe5y0r9v, m6b job_pqsfb18khtaszzr running; m1ultra job_mprpaa8cjysfs9a + m3ultra job_8zgegqrdxas5g8m queued); the r27 control and the r29 sweep are still in flight; state file sections 1/3/4/5/6/7/8/9 rewritten
- 2026-12-10T11:18:27Z pass (11:18Z, same directive): ROUND 29 STEP 1 on the M3 Ultra - job_3cs4yv30meqxq4m succeeded 10:59:54Z, log copied and reduced to fleet-r29-tune-m3ultra.json (MLflow run 2313fec5acee49579e1b1b8c21bab692; 45 runs), G1_CLOSED by the rule as written (a clean sweep: the fastest configuration in the KV 3072 batch-8 cell IS the table's (1, 4), +0.03 % in the KV 8192 cell; nothing built; Part B + ledger 11:14:07Z + gbrain); the four remaining sweeps submitted once each (m5pro-a job_nngn05ght82x1r9, m5pro-b job_rhyhwa5v9kzyfcf, m1ultra job_wq1wqszk9vg3kdd, m2air job_eqd228pm0endsy5; queued behind the round-30 jobs); reduce.py table_cfg for GPU family 10 corrected to (1, 4) before any family-10 result was read (Part B + ledger 11:17:48Z); tools/r30_verdict.py written and self-tested (11:11Z); the sync branch tip 6c4a8f7d recorded (Part B + ledger 11:04:54Z); round 30: four running, two queued; the round-27 control still queued
