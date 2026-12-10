# Inkling 2 Mini fleet hill climb: record, tools and the kept stack

Measured campaign: make Skippy's vendored llama.cpp server run Inkling 2 Mini
faster on every Apple Silicon device in the lab, with every verdict taken by a
rule written before the job ran. The standing rule of the campaign: a number is
a measurement only when it comes from a job log.

- `RECOVERY-STATE.md`: the state file every pass reads first (jobs in flight, the
  plan, the pass log).
- `record/FLEET.md`: Part A holds the pre-registered rounds (question, candidate,
  arms, hypotheses, validity, decision rule, as written before any submit); Part B
  holds the close-outs. `record/ledger-fleet.jsonl` is the machine-readable trail
  (one JSON object per event, `note_utc` is the real write time).
- `record/results/*.json`: the reduction of one job log each (`tools/reduce.py`).
  `record/LAB-TABLE.md` is the per-device table (`tools/table.py`).
- `record/verdicts.json`, `record/decision-trail-m6-100tps.tsv`: the standing arm
  per device and the M6 100 tok/s decision trail.
- `job-logs/<job id>.log`: the raw evidence behind every result file.
- `tools/`: reduce, verdict, record, table and MLflow export tools. Each writes
  only with `--write`, reads back what it wrote, and never prints credentials.
- `bundles/8f4a1385f678/`: the kept stack as the lab jobs apply it. 21 patches on
  llama.cpp pin `5bacb7c8` (skippy rev `ebd048c8`, the round-27 bundle):
  the DSpark draft graph (`dspark-series`), the instrumentation, the metal fusions,
  the IQ2 expert GEMV kernel and its M1/M2 generation defaults, and the drafters.
  `run_ab_m5pro15.sh` is the A/B harness; the protocol is fixed (archive prompt,
  ctx 4096, `-np 1 -fa on`, KV q4_0, 64 greedy tokens, draft depth 7, 3 reps per
  run, interleaved arms, identical output ids required).
- `port-to-main/`: the port test of that stack onto main's pin (`918fe468`):
  `port_test.sh` applies the 21 patches in harness order on the prepared tree and
  `PORT-TEST.txt` / `PORT-CONFLICTS.txt` record the result.

## State of the port to main's pin (2026-12-10)

The kept stack is not yet in `llama_cpp/patches`. On `918fe468` with main's queue:

- 9 of 21 patches apply cleanly: `opprofile`, `fusionstats`, `chunking`, `unfused`,
  `classrun`, `widebin`, `iq2kernel-cgoh`, `iq2xxs-m1-default`, `iq2xxs-m2-default`.
- `dspark-series` (20 conflict hunks), `slotorder` (13) and `fusion3d` (5) conflict:
  upstream landed its own Inkling 2 DSpark support (`33aeb17f8`), rebuilt the
  Inkling 2 graph with fewer ops in `mix()` and `control()` (`abca69200`) and the
  clip as `ggml_l2_norm` (`e683365a7`), so the fusions pattern-match a graph shape
  that no longer exists and must be re-derived against the new graph.
- `ctltanh`, `relbias`, `mixtail`, `convstore` and the four drafter patches depend
  on the patches above and cannot be evaluated until those land.

Each ported group enters the queue only with a measured verdict on the new pin,
taken by a rule written before its job (`record/FLEET.md`, Part A).
