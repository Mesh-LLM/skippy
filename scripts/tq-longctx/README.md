# Turbo4 long-context benchmark harness

Local, paired F16 vs Turbo4 decode measurement at several context depths. It
exists to find where Turbo4 decode diverges from F16 as context grows, which
the 8K speed gate did not surface.

## Usage

```bash
bash scripts/tq-longctx/run.sh /tmp/tq-longctx-bench
DEPTHS="4096 8192" bash scripts/tq-longctx/run.sh /tmp/tq-longctx-bench
```

Requires a release `skippy` binary at `target/release/skippy` with a packaged
Metal native runtime, and the Qwen3-8B Q4_K_M GGUF at
`~/.cache/turboquant-metal-models/Qwen3-8B-Q4_K_M.gguf`.

`run.sh` starts one server per arm and depth, waits for readiness, and runs
`bench.py` (three streaming reps, decode tokens per second over generated
tokens only). `compare.py` prints the paired table.

## Measurement discipline

These are local numbers, not qualification evidence. They are only meaningful
on an idle machine: under concurrent GPU or CPU load, per-rep spread reaches
150% and the comparison is noise. Check `uptime` and `ps -Ao pid,pcpu -r`
before trusting a run, and discard any result whose spread exceeds roughly 10%.
