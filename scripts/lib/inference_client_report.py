"""Fixed client/phase tables for the prospectively registered final protocol."""

from .inference_probe import PARAGRAPHS


def ratio(interval):
    low, high = interval["ci95"]
    return f'{interval["ratio"]:.4f} [{low:.4f}, {high:.4f}]'


def render(evidence):
    summary = evidence["summary"]
    lines = [f'### Registered client qualification: {evidence["configuration"]}', "",
             f'Main `{evidence["baseline_sha"]}` · candidate `{evidence["source_sha"]}`', "",
             f'Client non-regression claim: **{summary["claim_verdict"]}**. {summary["scope"]}.', "",
             "Ratios are candidate/main in each metric's native direction. Intervals are pointwise 95%,",
             "conservative t intervals over equally weighted AB/BA paired log means with unpooled variances.",
             "They assume independent Gaussian pairs; drift and heavy tails are not covered.",
             "Nested requests are not independent pairs.", "",
             "| Paragraphs | Client metric | Main | Candidate | A/B ratio [CI95] | A/A ratio [CI95] | Half-width | Registered decision |",
             "| ---: | --- | ---: | ---: | --- | --- | ---: | --- |"]
    names = {"ttft_ms": "TTFT ms (lower)", "tpot_ms": "TPOT ms (lower)",
             "request_tok_s": "Output tok/active request-second (higher)"}
    for endpoint in summary["client_endpoints"]:
        lines.append(f'| {PARAGRAPHS[endpoint["shape"]]} | {names[endpoint["metric"]]} | '
                     f'{endpoint["main"]:.3f} | {endpoint["candidate"]:.3f} | '
                     f'{ratio(endpoint["ab"])} | {ratio(endpoint["aa"])} | '
                     f'{endpoint["ratio_half_width"] * 100:.3f}% | '
                     f'{endpoint["claim_verdict"]}: {endpoint["comparison"]} |')
    lines += ["", "Absolute values are geometric means of per-arm summaries (median TTFT/TPOT;",
              "output rate is measured output tokens / summed measured request seconds for that shape).",
              "Warmups and other shapes are excluded. This is concurrency-one service rate, not capacity.",
              "TTFT includes connection setup. TPOT assumes one token in the first content event;",
              "the client process persists but each HTTP request opens a new connection.", "",
              "#### Fresh server-phase diagnostics", "",
              "Collected after client timing. These phase intervals are outside the client claim;",
              "a client pass does not prove server-phase non-regression. Historical inconclusive",
              "server-phase verdicts remain unchanged.", "",
              "| Paragraphs | Server phase latency | A/B ratio [CI95] | A/A ratio [CI95] |",
              "| ---: | --- | --- | --- |"]
    for endpoint in summary["server_phase_diagnostics"]:
        lines.append(f'| {PARAGRAPHS[endpoint["shape"]]} | {endpoint["metric"]} (lower) | '
                     f'{ratio(endpoint["ab"])} | {ratio(endpoint["aa"])} |')
    return "\n".join(lines) + "\n"
