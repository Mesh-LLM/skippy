"""Per-request timelines and load point summaries from a trace."""

import bisect
import statistics

from .trace_steps import median, percentile


def profiled(trace, skip):
    """Requests after the first `skip` (warm-up), with the steps between them."""
    requests = [r for r in trace.requests if r.tokens][skip:]
    if not requests:
        return [], []
    t0 = min(r.arrival for r in requests)
    t1 = max(r.tokens[-1] for r in requests)
    return requests, [s for s in trace.steps if t0 <= s.start <= t1]


def carries_prompt(steps, starts, a, b):
    """True when a step that starts in [a, b) carries prompt work."""
    lo = bisect.bisect_left(starts, a)
    hi = bisect.bisect_left(starts, b)
    return any(s.prompts > 0 for s in steps[lo:hi])


def timeline(request, steps, starts):
    arrival = request.arrival
    own = [s for s in steps if s.prompts > 0 and s.start >= arrival and s.end <= request.first_token + 0.5]
    times = [request.first_token] + request.tokens
    gaps = [b - a for a, b in zip(times, times[1:])]
    stall = sum(b - a for a, b in zip(times, times[1:]) if carries_prompt(steps, starts, a, b))
    return dict(rid=request.rid, prompt_tokens=request.prompt_tokens,
                admit_ms=request.admit_ms,
                wait_ms=(own[0].start - arrival) if own else 0.0,
                prompt_steps=len(own), stall_ms=stall,
                longest_gap_ms=max(gaps, default=0.0),
                first_token_ms=request.first_token - arrival,
                total_ms=request.tokens[-1] - arrival,
                hit=request.hit_kind or "none", matched_tokens=request.matched_tokens)


def request_table(trace, skip=2):
    requests, steps = profiled(trace, skip)
    starts = [s.start for s in steps]
    return [timeline(r, steps, starts) for r in requests]


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def summary(trace, skip=2):
    requests, steps = profiled(trace, skip)
    rows = request_table(trace, skip)
    if not rows:
        return dict(requests=0)
    window = max(r.tokens[-1] for r in requests) - min(r.arrival for r in requests)
    gaps = [b - a for r in requests
            for a, b in zip([r.first_token] + r.tokens, r.tokens)]
    first = [row["first_token_ms"] for row in rows]
    return dict(requests=len(rows),
                tokens_per_s=1000 * sum(r.output_tokens for r in requests) / window if window else None,
                first_token_p50=median(first), first_token_p95=percentile(first, 95),
                between_tokens_p50=median(gaps), between_tokens_p95=percentile(gaps, 95),
                wait_mean=mean([row["wait_ms"] for row in rows]),
                admit_mean=mean([row["admit_ms"] for row in rows]),
                stall_mean=mean([row["stall_ms"] for row in rows]),
                longest_gap_mean=mean([row["longest_gap_ms"] for row in rows]),
                prompt_steps_mean=mean([row["prompt_steps"] for row in rows]),
                hits=sum(1 for row in rows if row["hit"] != "none"))
