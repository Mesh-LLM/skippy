"""Offline streaming evidence guards; no model or hardware qualification."""

import json
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib import inference_client as client
from lib import inference_client_pilot as pilot
from lib.ci_artifacts import digest, write_json

MODEL = "fixture@" + "a" * 40


def response(prompt, position=0):
    n = prompt["max_tokens"]
    start = 1_000_000_000 + position * 300_000_000
    # Deliberately only two content events for 64/128 generated tokens.
    row = {"id": prompt["id"], "bucket": prompt["bucket"], "round": 0, "salt": None,
           "ok": True, "status": 200, "error": None, "count_mismatch": None,
           "n_tokens": n, "n_usage": n, "token_count_method": "usage", "finish_reason": "length",
           "n_token_events": 2, "t_send_ns": start, "t_end_ns": start + 210_000_000,
           "ttft_ms": 10, "tpot_ms": 190 / (n - 1), "e2e_ms": 205}
    doc = {"id": row["id"], "bucket": row["bucket"], "round": 0, "salt": None,
           "error": None, "max_tokens": n, "n_tokens": n, "token_count_method": "usage",
           "finish_reason": "length", "text": "coalesced output", "token_ids": None,
           "usage": {"completion_tokens": n, "prompt_tokens": 200 + int(prompt["bucket"][-1]),
                     "prompt_tokens_details": {"cached_tokens": 0}},
           "timings": {"t_send_ns": start, "event_ms": [10, 200], "event_token_ids": [None, None]}}
    return row, doc


def fixture(output):
    root = output / "inferencekit/ev_fixture"
    index = {"label": client.LABEL, "files": {}, "inputs": {}}
    rows = []
    for position, prompt in enumerate(client.prompts(MODEL)):
        row, doc = response(prompt, position)
        rows.append(row)
        relative = f'{prompt["bucket"]}/{prompt["id"]}.json'
        for kind, key, value in (("inputs", "inputs", client.expected_body(MODEL, prompt)),
                                 ("outputs", "files", doc)):
            path = root / kind / client.LABEL / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, value)
            index[key][relative] = digest(path)
    write_json(root / "outputs" / client.LABEL / "index.json", index)
    (root / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    paths = [("requests", root / "requests.jsonl"),
             ("outputs_index", root / "outputs" / client.LABEL / "index.json")]
    write_json(root / "evidence.json", {"evidence_id": "ev_fixture", "kind": "serve_benchmark",
               "provenance": {"tool_version": "0.1.1"}, "data": {"extends": None}, "limitations": [],
               "artifacts": [{"role": role, "path": str(path.relative_to(root)), "sha256": digest(path)}
                             for role, path in paths]})
    return root


class ClientTests(unittest.TestCase):
    def test_workload_cycles_shapes_and_has_two_unique_warmups_before_each_measurement(self):
        prompts = client.prompts(MODEL)
        self.assertEqual(len(prompts), 27)
        self.assertEqual([p["max_tokens"] for p in prompts], [64, 64, 128] * 9)
        prefixes = [p["messages"][0]["content"].splitlines()[0] for p in prompts]
        self.assertEqual(len(set(prefixes)), 27)
        self.assertEqual({len(p) for p in prefixes}, {4})
        self.assertEqual([p["bucket"] for p in prompts[2::3]], ["shape-0", "shape-1", "shape-2"] * 3)

    def test_reconstructs_timing_from_coalesced_content_and_usage_not_event_counts(self):
        p = client.prompts(MODEL)[2]
        row, doc = response(p)
        self.assertEqual(client.validate_request(row, doc, client.expected_body(MODEL, p), MODEL, p), 200)
        self.assertEqual(row["n_token_events"], 2)
        self.assertEqual(row["n_tokens"], 128)

    def test_rejects_missing_completion_cache_hits_count_fallback_and_bad_timing(self):
        p = client.prompts(MODEL)[2]
        changes = [lambda r, d: d.update(finish_reason=None),
                   lambda r, d: d["usage"].update(completion_tokens=127),
                   lambda r, d: d["usage"]["prompt_tokens_details"].update(cached_tokens=1),
                   lambda r, d: r.update(token_count_method="sse_events"),
                   lambda r, d: r.update(ok=False, error="stream ended early"),
                   lambda r, d: d["timings"].update(event_ms=[200, 10]),
                   lambda r, d: r.update(tpot_ms=99),
                   lambda r, d: r.update(e2e_ms=100)]
        for change in changes:
            with self.subTest(change=change):
                row, doc = response(p)
                change(row, doc)
                with self.assertRaises(ValueError):
                    client.validate_request(row, doc, client.expected_body(MODEL, p), MODEL, p)

    def test_raw_verification_excludes_warmups_and_requires_complete_hashes(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            root = fixture(output)
            result = client.verify(output, MODEL)
            self.assertEqual(len(result["samples"]), 9)
            self.assertAlmostEqual(result["summaries"][0]["request_tok_s"], 128000 / 205)
            path = root / "outputs/qualification/shape-0/r0-s0-measured.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                client.verify(output, MODEL)

    def test_failures_retain_status_and_partial_tool_files(self):
        with TemporaryDirectory() as temporary, patch.object(client, "command", side_effect=RuntimeError("partial")):
            output = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, "partial"):
                client.measure(MODEL, output)
            self.assertTrue((output / "client-prompts.jsonl").is_file())
            self.assertEqual(json.loads((output / "client-probe.json").read_text())["status"], "failed")

    def test_sizing_has_eight_independent_balanced_main_pairs_and_never_a_final_verdict(self):
        registration = pilot.registration()
        config = registration["configurations"][0]
        designs = pilot.schedule(registration["baseline_sha"], config)
        self.assertEqual(len(designs), 16)
        self.assertEqual([d["arm"] for d in designs[:4]], ["a", "b", "b", "a"])
        evidence = {"baseline_sha": registration["baseline_sha"], "configuration": config,
                    "registration": registration, "placements": [{"node": "fixture"}], "runs": []}
        for design in designs:
            evidence["runs"].append({**design, "placements": evidence["placements"], "quality": "passed",
                                    "samples": {"status": "passed", "summaries": [
                                        {"ttft_ms": 100, "tpot_ms": 10, "request_tok_s": 50}] * 3}})
        result = pilot.summarize(evidence)
        self.assertEqual(result["performance_verdict"], "NOT RUN")
        self.assertEqual(result["independent_pairs"], 8)
        self.assertEqual(len(result["endpoints"]), 9)
        evidence["runs"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            pilot.summarize(evidence)

    def test_sizing_arm_retains_native_gates_and_archive(self):
        run = run_path(str(client.ROOT / "scripts/inference-paired.py"))["run_arm"]
        design = pilot.schedule(pilot.registration()["baseline_sha"], "qwen3-coder-30b-a3b-split")[0]
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch.dict(run.__globals__, EXECUTE=lambda *args, **kwargs: self.assertIs(kwargs["probe"], client.measure)):
                run(design, output, design["source_sha"], "fixture", "split", output)
            self.assertTrue((output / "client-0-a-evidence.tar.gz").is_file())
        execute = run_path(str(client.ROOT / "scripts/inference-paired.py"))["execute"]
        with self.assertRaisesRegex(ValueError, "registered baseline"):
            execute("qwen35-4b", "standalone", "legacy", "client-pilot")


if __name__ == "__main__":
    unittest.main()
