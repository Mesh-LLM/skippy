"""Offline crossover orchestration and failure cleanup guards."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from lib import inference_client_affinity as crossover


def threads(ticks):
    return {100: {"comm": "skippy", "cpu_ticks": 0, "start_ticks": 1},
            110: {"comm": "skippy-iteratio", "cpu_ticks": ticks, "start_ticks": 2}}


def stream(request):
    n = request["max_tokens"]
    usage = {"prompt_tokens": 100, "completion_tokens": n, "prompt_tokens_details": {"cached_tokens": 0}}
    timing = {"prompt_n": 100, "predicted_n": n, "prompt_ms": 10, "predicted_ms": 100}
    rows = [{"choices": [{"delta": {"content": "answer"}, "finish_reason": "length"}]},
            {"choices": [], "usage": usage, "timings": timing}]
    return {"raw_sse": "".join('data: '+json.dumps(r)+'\n\n' for r in rows)+"data: [DONE]\n\n"}


class CrossoverTests(unittest.TestCase):
    def test_registered_two_server_three_repetition_crossover_is_balanced(self):
        design = crossover.registration()
        self.assertEqual(design["arms"], [["stock", "pinned", "stock"], ["pinned", "stock", "pinned"]])
        self.assertEqual(len(crossover.schedule(design["baseline_sha"], design["configuration"])), 2)
        with self.assertRaises(ValueError):
            crossover.schedule("b" * 40, design["configuration"])

    def test_restores_owned_thread_even_when_measurement_fails(self):
        design = crossover.registration()
        affinity = Mock(tid=110, target={"start_ticks": 2}, initial=threads(160))
        affinity.restore.return_value = threads(160)
        with TemporaryDirectory() as temporary, patch.object(crossover.platform, "node", return_value=design["hostname"]), \
                patch.object(crossover, "snapshot", side_effect=[threads(0), threads(80), threads(80), threads(160)]), \
                patch.object(crossover, "capture_stream", side_effect=stream), \
                patch.object(crossover, "Affinity", return_value=affinity), \
                patch.object(crossover, "noise_measure", side_effect=RuntimeError("injected")):
            output = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, "injected"):
                crossover.measure("fixture@"+'a'*40, output, 100, 0)
            proof = json.loads((output / "affinity-proof.json").read_text())
            self.assertEqual(proof["status"], "failed")
            self.assertEqual(proof["restoration"], "verified")
            self.assertEqual(len(proof["identification"]), 2)
            affinity.restore.assert_called_once()


if __name__ == "__main__":
    unittest.main()
