"""Offline contract tests for the 20-request Mooncake PR micro-trace."""

import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib import inference_pr_trace as pr_trace
from lib import inference_probe, inference_throughput
from lib.inference_inputs import fixture
from lib.jy_qualification import Pilot


def valid_summary(requests=pr_trace.PR_TRACE_REQUESTS):
    return {
        "is_complete": True,
        "request_count": {"avg": float(requests)},
        "request_error_rate": {"avg": 0.0},
        "error_summary": [],
        "output_token_throughput": {"avg": 180.5},
        "time_to_first_token": {"p50": 42.1},
        "inter_token_latency": {"p50": 18.4},
        "request_throughput": {"avg": 1.4},
    }


def valid_jsonl_lines(requests=pr_trace.PR_TRACE_REQUESTS):
    lines = [{"metadata": {"benchmark_phase": "warmup"}, "metrics": {"output_sequence_length": 128}}]
    for idx in range(requests):
        lines.append({
            "metadata": {"benchmark_phase": "profiling"},
            "metrics": {"output_sequence_length": 128},
            "index": idx,
        })
    return lines


def valid_receipt(sha="a" * 40):
    return {
        "schema_version": 1,
        "workload": pr_trace.PR_TRACE_WORKLOAD,
        "source_sha": sha,
        "configuration": pr_trace.PR_TRACE_CONFIGURATION,
        "trace_sha256": pr_trace.trace_digest(),
        "concurrency": pr_trace.PR_TRACE_CONCURRENCY,
        "requests": pr_trace.PR_TRACE_REQUESTS,
        "output_tok_s": 180.5,
        "ttft_ms_p50": 42.1,
        "itl_ms_p50": 18.4,
        "request_per_s": 1.4,
    }


class PRTraceManifestTests(unittest.TestCase):
    def test_pr_trace_jsonl_has_20_valid_multi_turn_rows_fitting_4k_ctx(self):
        path = pr_trace.ROOT / pr_trace.PR_TRACE_PATH
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), pr_trace.PR_TRACE_REQUESTS)
        sessions = {}
        for row in rows:
            self.assertEqual(set(row), {"session_id", "input_length", "output_length", "hash_ids"})
            self.assertGreater(row["input_length"], 0)
            self.assertGreater(row["output_length"], 0)
            self.assertLessEqual(row["input_length"] + row["output_length"], pr_trace.PR_TRACE_CONTEXT)
            self.assertTrue(row["hash_ids"])
            sessions.setdefault(row["session_id"], []).append(row)
        self.assertEqual(len(sessions), 5)
        for turns in sessions.values():
            self.assertEqual(len(turns), 4)
            for prev, curr in zip(turns, turns[1:]):
                self.assertGreater(curr["input_length"], prev["input_length"])
                self.assertEqual(curr["hash_ids"][:len(prev["hash_ids"])], prev["hash_ids"])

    def test_validate_pr_trace_accepts_valid_and_rejects_tampering(self):
        sha = "a" * 40
        base = valid_receipt(sha)
        pr_trace.validate_pr_trace(base, sha, pr_trace.PR_TRACE_CONFIGURATION, base["trace_sha256"])

        bad_cases = [
            lambda d: d.update(source_sha="b" * 40),
            lambda d: d.update(configuration="other-standalone"),
            lambda d: d.update(trace_sha256="0" * 64),
            lambda d: d.update(requests=19),
            lambda d: d.update(concurrency=1),
            lambda d: d.update(output_tok_s=0),
            lambda d: d.update(ttft_ms_p50=float("nan")),
            lambda d: d.pop("itl_ms_p50"),
            lambda d: d.update(extra_field=1),
        ]
        for mutate in bad_cases:
            copy = dict(base)
            mutate(copy)
            with self.assertRaises(ValueError):
                pr_trace.validate_pr_trace(copy, sha, pr_trace.PR_TRACE_CONFIGURATION, base["trace_sha256"])

    def test_parse_pr_trace_exports_fails_closed_on_cut_short_or_errors(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "profile_export_aiperf.json").write_text(json.dumps(valid_summary()), encoding="utf-8")
            (directory / "profile_export.jsonl").write_text(
                "\n".join(json.dumps(row) for row in valid_jsonl_lines()), encoding="utf-8"
            )
            metrics = pr_trace.parse_pr_trace_exports(directory)
            self.assertEqual(metrics["output_tok_s"], 180.5)

            # Cut-short stream (missing output_sequence_length)
            cut_short = valid_jsonl_lines()
            cut_short[1]["metrics"].pop("output_sequence_length")
            (directory / "profile_export.jsonl").write_text(
                "\n".join(json.dumps(row) for row in cut_short), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "cut short"):
                pr_trace.parse_pr_trace_exports(directory)

            # Error record
            errored = valid_jsonl_lines()
            errored[1]["error"] = {"code": 500, "message": "boom"}
            (directory / "profile_export.jsonl").write_text(
                "\n".join(json.dumps(row) for row in errored), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "recorded error"):
                pr_trace.parse_pr_trace_exports(directory)

    def test_collect_fetches_pr_trace_when_qualification_sets_pr_trace_true(self):
        sha = "a" * 40
        model = "qwen35-4b"
        row = {"id": model + "-standalone", "mode": "standalone"}
        job = {"id": "job_test", "repo_rev": sha, "status": "succeeded",
               "runs": [{"id": "run_test", "status": "succeeded"}]}
        qualification = {"source_sha": sha, "model": model, "mode": "standalone",
                         "profile": "pr", "status": "passed", "pr_trace": True}
        cases = json.loads(Path("ci/inference-quality.json").read_text())
        response = {"timings": {"prompt_n": 3, "prompt_ms": 2, "predicted_n": 1, "predicted_ms": 3},
                    "usage": {"prompt_tokens_details": {"cached_tokens": 1}}}
        samples = [{"case": case, "response": response, "passed": True} for case in cases]
        inputs = fixture(model)
        coordinate = f'{inputs["repo"]}@{inputs["revision"]}'
        probes = {"schema_version": 1, "workload": inference_probe.WORKLOAD, "status": "passed", "samples": []}
        for index in range(3):
            pair = {}
            for warmup in (True, False):
                payload = inference_probe.payload(coordinate, index, warmup)
                pair["warmup" if warmup else "measured"] = {
                    "payload": payload, "client_ms": 10,
                    "response": {"choices": [{"message": {"content": "answer"}}],
                                 "timings": {"prompt_n": 200 + index, "prompt_ms": 2,
                                             "predicted_n": payload["max_tokens"], "predicted_ms": 3},
                                 "usage": {"prompt_tokens": 200 + index,
                                           "completion_tokens": payload["max_tokens"],
                                           "prompt_tokens_details": {"cached_tokens": 0}}}}
            probes["samples"].append(pair)
        pilot = Pilot()
        replies = [
            io.BytesIO(json.dumps(qualification).encode()),
            io.BytesIO(json.dumps(samples).encode()),
            io.BytesIO(json.dumps(probes).encode()),
            io.BytesIO(json.dumps(valid_receipt(sha)).encode()),
        ]
        with TemporaryDirectory() as directory, patch.object(pilot, "auth", return_value="test"), \
                patch.object(pilot.opener, "open", side_effect=replies):
            output = Path(directory)
            inference_throughput.collect(pilot, job, row, sha, output, model)
            saved = json.loads((output / f'{row["id"]}-pr-trace.json').read_text())
        self.assertEqual(saved["job_id"], "job_test")
        self.assertEqual(saved["run_id"], "run_test")
        self.assertEqual(saved["output_tok_s"], 180.5)

    def test_run_pr_trace_omits_max_context_length_for_mooncake_trace(self):
        sha = "a" * 40
        inputs = fixture("qwen35-4b")
        metrics = {
            "output_tok_s": 180.5,
            "ttft_ms_p50": 42.1,
            "itl_ms_p50": 18.4,
            "request_per_s": 1.4,
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer_dir = root / "tokenizer"
            for name in inputs["tokenizer_files"]:
                asset = tokenizer_dir / name
                asset.parent.mkdir(parents=True, exist_ok=True)
                asset.write_text("ok", encoding="utf-8")
            output = root / "output"
            output.mkdir()

            with patch.object(pr_trace, "command", side_effect=[str(tokenizer_dir), ""]) as cmd, \
                    patch.object(pr_trace, "downloaded_path", return_value=tokenizer_dir), \
                    patch.object(pr_trace, "parse_pr_trace_exports", return_value=metrics):
                receipt = pr_trace.run_pr_trace(
                    "Qwen/Qwen3.5-4B", inputs, output, sha, pr_trace.PR_TRACE_CONFIGURATION
                )

        self.assertEqual(cmd.call_count, 2)
        args = cmd.call_args_list[1].args[0]
        self.assertNotIn("--max-context-length", args)
        self.assertIn("--use-server-token-count", args)
        self.assertEqual(
            [args[args.index(flag) + 1] for flag in (
                "--custom-dataset-type",
                "--input-file",
                "--request-count",
                "--warmup-request-count",
                "--concurrency",
                "--extra-inputs",
            )],
            ["mooncake_trace", "ci/inference-pr-trace.jsonl", "20", "2", "4", "ignore_eos:true"],
        )
        self.assertEqual(receipt["output_tok_s"], 180.5)


if __name__ == "__main__":
    unittest.main()
