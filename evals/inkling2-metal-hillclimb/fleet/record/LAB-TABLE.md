**Lab performance table** (rebuilt 2026-12-11T03:46:27Z from `record/results/*.json`; tokens per second on the fixed test at draft depth 7; start = round 18 robust mean, now = mean of 6 runs of the standing arm; ceiling = the streaming ceiling measured in round 20; one third of the ceiling = the proposed goal, not set by the operator)

| Device | Start (round 18) | Now | Change | Share of ceiling | One third of ceiling | Status |
|---|---:|---:|---:|---:|---:|---|
| M1 Ultra | 68.83 | 71.73 | +4.2 % | 12.8 % | ≥ 187 | gain kept |
| M2 Air | 15.07 | 14.89 | -1.2 % | 22.6 % | ≥ 22 | gain kept (a lower bound) |
| M3 Ultra | 153.29 | 152.99 | -0.2 % | 24.7 % | ≥ 207 | flat |
| M5 Pro A | 106.11 | 105.94 | -0.2 % | 47.9 % | ≥ 74 | flat |
| M5 Pro B | 105.49 | 105.45 | -0.0 % | 47.7 % | ≥ 74 | flat |
| M6 a | 71.74 | – | – | 58 % | ≥ 41 | not measured since the start |
| M6 b | 71.88 | 73.91 | +2.8 % | 60.1 % | ≥ 41 | gain kept (round 29) |

Notes (one per device, from the recovered record):

- **M1 Ultra:** round 25, KEPT 2026-12-09T22:58:53Z: the reference gate_up kernel is the M1 default in code, no knob
- **M2 Air:** round 26, KEPT 2026-12-10: the ru_oh gate_up kernel is the M2 default in code (the 17th backend patch, after the round-25 patch); H1 +8.86 % (se 0.77 %, 6/6) on a valid job (V2 = pairs 2-6, +0.35 %, se 0.64 %); H2 off vs defaults -1.03 % rejected; the number is a lower bound - the machine ran busy throughout (settle gave up at load 1.87)
- **M3 Ultra:** round 28: no exact gate_up kernel reaches +1.0 % in situ
- **M5 Pro A:** the candidate measured +1.99 % in round 24 (rejected as not proven) and +1.952 % (se 0.113 %, 6 of 6) on this node in round 27; round 27 is REVERTED by the rule as written because node B's standard error (0.448 %) exceeded the pre-registered 0.3 %; the pipeline is unchanged
- **M5 Pro B:** the candidate measured +2.16 % in round 24 and +2.163 % in round 27 (6 of 6 pairs in favour) with a standard error of 0.448 %, above the pre-registered 0.3 %: round 27 is REVERTED by the rule as written; the pipeline is unchanged
- **M6 a:** left alone as agreed (a co-tenant runs on it)
- **M6 b:** round 29 step 2: KEPT - defaults against table +2.118 % (se 0.118 %, 6 of 6 pairs positive, robust +2.118 %); table against old 1.939 % (se 0.065 %); the family's row (2, 4) at the fleet point becomes a patch of the kept stack; the standing number is this job's defaults mean

**Main's pin - the sync bench (round 30)** (llama.cpp `918fe468`, skippy `db181d1a`: `main` = main as it stands, `main + ported` = the same plus the fourteen campaign queue entries and the fourteen portable patches; one job per device, a rule written before the jobs; the standing numbers above are the full stack on the old base and do not change this round)

| Device | main | main + ported | ported against main (paired mean, se, pairs) | Main reference on the new pin | Decision | Label |
|---|---:|---:|---|---:|---|---|
| M1 Ultra | 59.152 | 64.415 | +8.917 % (se 8.160 %, 5 of 6) | none (invalid job) | UNDECIDED | - |
| M2 Air | 15.853 | 15.330 | -2.960 % (se 2.652 %, 2 of 6) | none (invalid job) | UNDECIDED | lower bound (node busy) |
| M3 Ultra | 106.904 | 132.262 | +23.721 % (se 0.139 %, 6 of 6) | 132.262 | KEPT | - |
| M5 Pro A | 82.783 | 95.151 | +14.945 % (se 0.788 %, 6 of 6) | 82.783 | REVERT | REVERT is the rule as written (the standard-error clause alone); the ported set is PROPOSED for this generation by the operator's decision of 2026-12-10T20:12Z |
| M5 Pro B | 82.257 | 95.659 | +16.294 % (se 0.721 %, 6 of 6) | 82.257 | REVERT | REVERT is the rule as written (the standard-error clause alone); the ported set is PROPOSED for this generation by the operator's decision of 2026-12-10T20:12Z |
| M6 b | 57.574 | 61.848 | +7.425 % (se 0.060 %, 6 of 6) | 61.848 | KEPT | - |

Notes of the main-pin block (one per device):

- **M1 Ultra:** round 30: UNDECIDED - the job and its one re-run are both invalid (proof; V4 spread); nothing is kept or reverted
- **M2 Air:** round 30: UNDECIDED - the job and its one re-run are both invalid (V4 spread); nothing is kept or reverted; the re-run is labelled "lower bound (node busy)"
- **M3 Ultra:** round 30: KEPT - sync against main +23.721 % (se 0.139 %, 6 of 6 pairs, robust +23.720 %); the 28 entries are proposed for llama_cpp/patches for this generation; the main reference is the sync mean
- **M5 Pro A:** round 30: REVERT - sync against main +14.945 % (se 0.788 %, 6 of 6 pairs, robust +14.940 %); the ported set is not proposed for this generation; the next round splits it; the main reference is the old mean; NOTE: the REVERT rests on the standard-error clause alone (se above 0.3 %) while the paired mean is positive on 6 of 6 pairs - the rule as written, flagged to the operator; OPERATOR DECISION 2026-12-10T20:12Z ("2 - yes"): as the operator's own decision, not a rule outcome, the ported set IS proposed for the M5 Pro A generation (GPU family 10); the decision field stays REVERT as the rule gives it
- **M5 Pro B:** round 30: REVERT - sync against main +16.294 % (se 0.721 %, 6 of 6 pairs, robust +16.293 %); the ported set is not proposed for this generation; the next round splits it; the main reference is the old mean; NOTE: the REVERT rests on the standard-error clause alone (se above 0.3 %) while the paired mean is positive on 6 of 6 pairs - the rule as written, flagged to the operator; OPERATOR DECISION 2026-12-10T20:12Z ("2 - yes"): as the operator's own decision, not a rule outcome, the ported set IS proposed for the M5 Pro B generation (GPU family 10); the decision field stays REVERT as the rule gives it
- **M6 b:** round 30: KEPT - sync against main +7.425 % (se 0.060 %, 6 of 6 pairs, robust +7.423 %); the 28 entries are proposed for llama_cpp/patches for this generation; the main reference is the sync mean

**The remaining port (round 31)** (llama.cpp `918fe468`, skippy `b47d9179`: `sync` = the round-30 stack, the checkout's queue with the fourteen campaign entries plus the fourteen portable patches; `full` = the same plus the seven ported patches; one job per device, a rule written before the jobs; the standing numbers above do not change this round)

| Device | sync | full | full against sync (paired mean, se, pairs) | Against the standing number: sync, full | Decision | Label |
|---|---:|---:|---|---|---|---|
| M1 Ultra | 69.271 | 74.803 | +7.986 % (se 0.132 %, 6 of 6) | -3.431 %, +4.281 % | KEPT | - |
| M2 Air | 17.516 (invalid job) | 18.748 (invalid job) | not read (invalid job) | not read (invalid job) | UNDECIDED | lower bound (node busy) |
| M3 Ultra | 132.816 | 148.983 | +12.174 % (se 0.295 %, 6 of 6) | -13.185 %, -2.617 % | KEPT | - |
| M5 Pro A | 97.125 | 102.405 | +5.435 % (se 0.186 %, 6 of 6) | -8.319 %, -3.335 % | KEPT | - |
| M5 Pro B | 96.345 | 101.599 | +5.454 % (se 0.138 %, 6 of 6) | -8.637 %, -3.655 % | KEPT | - |
| M6 b | 61.948 | 64.837 | +4.664 % (se 0.110 %, 6 of 6) | -16.183 %, -12.275 % | KEPT | - |

Notes of the remaining-port block (one per device):

- **M1 Ultra:** round 31: KEPT - full (the round-30 stack + the seven ported patches) against sync +7.986 % (se 0.132 %, 6 of 6 pairs, robust +7.986 %); the seven patches are proposed for llama_cpp/patches for this generation after the twenty-eight
- **M2 Air:** round 31: UNDECIDED - the job and its one re-run are both invalid (V4 spread); nothing is kept or reverted; the re-run is labelled "lower bound (node busy)"
- **M3 Ultra:** round 31: KEPT - full (the round-30 stack + the seven ported patches) against sync +12.174 % (se 0.295 %, 6 of 6 pairs, robust +12.172 %); the seven patches are proposed for llama_cpp/patches for this generation after the twenty-eight
- **M5 Pro A:** round 31: KEPT - full (the round-30 stack + the seven ported patches) against sync +5.435 % (se 0.186 %, 6 of 6 pairs, robust +5.436 %); the seven patches are proposed for llama_cpp/patches for this generation after the twenty-eight
- **M5 Pro B:** round 31: KEPT - full (the round-30 stack + the seven ported patches) against sync +5.454 % (se 0.138 %, 6 of 6 pairs, robust +5.453 %); the seven patches are proposed for llama_cpp/patches for this generation after the twenty-eight
- **M6 b:** round 31: KEPT - full (the round-30 stack + the seven ported patches) against sync +4.664 % (se 0.110 %, 6 of 6 pairs, robust +4.664 %); the seven patches are proposed for llama_cpp/patches for this generation after the twenty-eight
- **M3 Ultra:** round 34 (the no-speculation climb M3U-NS, depth 0 - NOT a depth-7 number of the table above): c1 KEPT 2026-12-11T14:33:51Z - the fourteen Metal-side bundle patches against the review branch at c1d8ffcd, 36.696 -> 40.432 tok/s, +10.189 % (se 0.599 %, 6 of 6 pairs, robust +10.183 %); round zero is 36.696, the standing number 40.432 (the first milestone 55.044 and the target 100 tok/s are not reached); the climb-branch commit is flagged for the operator; c2 (a depth-0 profile job, no verdict) submitted 2026-12-11T15:08:11Z
