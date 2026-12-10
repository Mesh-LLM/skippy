**Lab performance table** (rebuilt 2026-12-10T10:47:21Z from `record/results/*.json`; tokens per second on the fixed test at draft depth 7; start = round 18 robust mean, now = mean of 6 runs of the standing arm; ceiling = the streaming ceiling measured in round 20; one third of the ceiling = the proposed goal, not set by the operator)

| Device | Start (round 18) | Now | Change | Share of ceiling | One third of ceiling | Status |
|---|---:|---:|---:|---:|---:|---|
| M1 Ultra | 68.83 | 71.73 | +4.2 % | 12.8 % | ≥ 187 | gain kept |
| M2 Air | 15.07 | 14.89 | -1.2 % | 22.6 % | ≥ 22 | gain kept (a lower bound) |
| M3 Ultra | 153.29 | 152.99 | -0.2 % | 24.7 % | ≥ 207 | flat |
| M5 Pro A | 106.11 | 105.94 | -0.2 % | 47.9 % | ≥ 74 | flat |
| M5 Pro B | 105.49 | 105.45 | -0.0 % | 47.7 % | ≥ 74 | flat |
| M6 a | 71.74 | – | – | 58 % | ≥ 41 | not measured since the start |
| M6 b | 71.88 | 72.28 | +0.5 % | 58.8 % | ≥ 41 | small gain kept |

Notes (one per device, from the recovered record):

- **M1 Ultra:** round 25, KEPT 2026-12-09T22:58:53Z: the reference gate_up kernel is the M1 default in code, no knob
- **M2 Air:** round 26, KEPT 2026-12-10: the ru_oh gate_up kernel is the M2 default in code (the 17th backend patch, after the round-25 patch); H1 +8.86 % (se 0.77 %, 6/6) on a valid job (V2 = pairs 2-6, +0.35 %, se 0.64 %); H2 off vs defaults -1.03 % rejected; the number is a lower bound - the machine ran busy throughout (settle gave up at load 1.87)
- **M3 Ultra:** round 28: no exact gate_up kernel reaches +1.0 % in situ
- **M5 Pro A:** the candidate measured +1.99 % in round 24 (rejected as not proven) and +1.952 % (se 0.113 %, 6 of 6) on this node in round 27; round 27 is REVERTED by the rule as written because node B's standard error (0.448 %) exceeded the pre-registered 0.3 %; the pipeline is unchanged
- **M5 Pro B:** the candidate measured +2.16 % in round 24 and +2.163 % in round 27 (6 of 6 pairs in favour) with a standard error of 0.448 %, above the pre-registered 0.3 %: round 27 is REVERTED by the rule as written; the pipeline is unchanged
- **M6 a:** left alone as agreed (a co-tenant runs on it)
- **M6 b:** round 22 kept the fleet kernel as the default; round 28: no exact gate_up kernel reaches +1.0 %
