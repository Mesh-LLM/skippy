"""Offline streamed-native diagnostic guards; no profiler or device claim."""

import json
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib import inference_client_noise as noise
from lib.inference_client import prompts, expected_body

MODEL = "fixture@" + "a" * 40


def stream(request):
    n = request["max_tokens"]
    shape = request["messages"][0]["content"].count("Record ")
    chunks = [{"choices": [{"delta": {"role": "assistant"}}]},
              {"choices": [{"delta": {"content": "answer"}}]},
              {"choices": [], "usage": {"prompt_tokens": shape, "completion_tokens": n,
                                        "prompt_tokens_details": {"cached_tokens": 0}},
               "timings": {"prompt_n": shape, "predicted_n": n, "prompt_ms": 20, "predicted_ms": 100}},
              {"choices": [{"delta": {}, "finish_reason": "length"}]}]
    return "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"


class NoiseTests(unittest.TestCase):
    def test_raw_stream_retains_native_phase_and_complete_usage(self):
        request = expected_body(MODEL, prompts(MODEL)[2])
        result = noise.parse(stream(request), request)
        self.assertEqual(result["timings"]["predicted_n"], 128)
        self.assertEqual(result["text"], "answer")

    def test_missing_done_cache_hits_truncation_and_missing_native_timing_fail(self):
        request = expected_body(MODEL, prompts(MODEL)[2])
        raw = stream(request)
        for bad in (raw.replace("data: [DONE]\n\n", ""), raw.replace('"cached_tokens": 0', '"cached_tokens": 1'),
                    raw.replace('"completion_tokens": 128', '"completion_tokens": 127'),
                    raw.replace('"timings": {', '"missing_timings": {')):
            with self.assertRaises(ValueError):
                noise.parse(bad, request)

    def test_own_registration_is_main_only_and_never_a_final_verdict(self):
        registration = noise.registration()
        arms = noise.schedule(registration["baseline_sha"], registration["configuration"])
        self.assertEqual(len(arms), 2)
        self.assertTrue(all(a["source_sha"] == registration["baseline_sha"] for a in arms))
        with self.assertRaises(ValueError):
            noise.schedule("b" * 40, registration["configuration"])

    def test_instrumented_capture_retains_all_original_client_request_bodies_and_raw_streams(self):
        def curl(args, timeout):
            request = json.loads(args[args.index("--data-binary") + 1])
            return stream(request)
        with TemporaryDirectory() as temporary, patch.object(noise, "curl", side_effect=curl), \
                patch.object(noise, "host_record", return_value={"monotonic_ns": 1}), \
                patch.object(noise, "diagnostics", return_value=nullcontext()):
            output = Path(temporary)
            noise.measure(MODEL, output)
            result = json.loads((output / "client-noise.json").read_text())
            self.assertEqual(result["status"], "diagnostic-complete")
            self.assertTrue(result["diagnostic_only"])
            self.assertEqual(len(result["samples"]), 27)
            self.assertTrue(all("raw_sse" in s for s in result["samples"]))
            self.assertTrue(all(s["completed_ns"] >= s["started_ns"] for s in result["samples"]))
            self.assertEqual([s["request"] for s in result["samples"]],
                             [expected_body(MODEL, p) for p in prompts(MODEL)])


if __name__ == "__main__":
    unittest.main()
