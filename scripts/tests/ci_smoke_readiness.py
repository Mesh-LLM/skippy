"""Readiness retries retain their deadline and never replay inference requests."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lib import ci_smoke

CPU_VARIANTS = [{"features": ["avx2"]}, {"features": ["avx"], "libraries": {"ggml-cpu.dll": "cpu-avx/ggml-cpu.dll"}}]


class Readiness(unittest.TestCase):
    def setUp(self):
        self.server = SimpleNamespace(poll=lambda: None)
        self.endpoint = "http://127.0.0.1:40000/v1"
        self.response = {"object": "chat.completion", "choices": [
            {"message": {"role": "assistant", "content": "Hello"}},
        ], "usage": {"completion_tokens": 1}}

    def test_transient_probe_errors_can_recover_before_completion(self):
        for error in (subprocess.TimeoutExpired("curl", 4), subprocess.CalledProcessError(28, "curl")):
            with self.subTest(error=type(error).__name__), \
                    patch.object(ci_smoke, "curl", side_effect=[error, "{}", json.dumps(self.response)]) as curl, \
                    patch.object(ci_smoke.time, "sleep"):
                result = ci_smoke.completion(self.server, self.endpoint, ci_smoke.time.monotonic() + 10)
            self.assertEqual(result, self.response)
            self.assertEqual(curl.call_count, 3)
            self.assertEqual(curl.call_args_list[0].args[0], [self.endpoint + "/models"])
            self.assertEqual(curl.call_args_list[1].args[0], [self.endpoint + "/models"])

    def test_probe_timeouts_cannot_outlive_the_readiness_deadline(self):
        with patch.object(ci_smoke, "curl", side_effect=subprocess.TimeoutExpired("curl", 4)) as curl, \
                patch.object(ci_smoke.time, "monotonic", side_effect=[0, 1, 700]), \
                patch.object(ci_smoke.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "server readiness deadline"):
                ci_smoke.completion(self.server, self.endpoint, 1000)
        curl.assert_called_once()

    def test_completion_timeout_is_not_retried_as_a_readiness_probe(self):
        with patch.object(ci_smoke, "curl", side_effect=["{}", subprocess.TimeoutExpired("curl", 122)]) as curl:
            with self.assertRaises(subprocess.TimeoutExpired):
                ci_smoke.completion(self.server, self.endpoint, ci_smoke.time.monotonic() + 10)
        self.assertEqual(curl.call_count, 2)

    def test_completion_uses_only_the_time_left_after_readiness(self):
        for seconds, ready, expected in ((120, 590, 120), (600, 590, 260), (600, 10, 600)):
            with self.subTest(seconds=seconds, ready=ready), \
                    patch.object(ci_smoke.time, "monotonic", side_effect=[0, ready, ready, ready + 1]), \
                    patch.object(ci_smoke, "curl", side_effect=["{}", json.dumps(self.response)]) as curl:
                self.assertEqual(ci_smoke.completion(self.server, self.endpoint, 850, seconds), self.response)
                self.assertEqual(curl.call_args.args[1], expected)

    def test_readiness_that_exhausts_the_deadline_never_starts_inference(self):
        for ready in (10, 10.25):
            with self.subTest(ready=ready), \
                    patch.object(ci_smoke.time, "monotonic", side_effect=[0, 9, ready]), \
                    patch.object(ci_smoke, "curl", return_value="{}") as curl:
                with self.assertRaisesRegex(RuntimeError, "completion deadline"):
                    ci_smoke.completion(self.server, self.endpoint, 10, 600)
                curl.assert_called_once_with([self.endpoint + "/models"], 2)

    def test_late_completion_cannot_pass_the_smoke(self):
        with patch.object(ci_smoke.time, "monotonic", side_effect=[0, 590, 590, 851]), \
                patch.object(ci_smoke, "curl", side_effect=["{}", json.dumps(self.response)]) as curl:
            with self.assertRaisesRegex(RuntimeError, "completion deadline"):
                ci_smoke.completion(self.server, self.endpoint, 850, 600)
            self.assertEqual(curl.call_count, 2)

    def test_an_older_cpu_is_emulated_or_gets_only_its_own_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            product_input, model = Path(tmp) / "input", Path(tmp) / "model.gguf"
            model.touch()
            server = SimpleNamespace(poll=lambda: None, returncode=0)
            manifests = []

            def unpack(_host, runtime, _input, product):
                directory = product / "native-runtimes" / runtime["id"]
                directory.mkdir(parents=True)
                (directory / "ggml-cpu.dll").write_text("normal")
                ci_smoke.artifacts.write_json(directory / "manifest.json", {"runtime": {
                    "platform": {"cpu_variants": CPU_VARIANTS}, "files": {"ggml-cpu.dll": "normal"}}})
                manifests.append(directory / "manifest.json")
                return product / "skippy"

            def start(args, *_args, **_streams):
                runtime = ci_smoke.artifacts.read_json(manifests[-1])["runtime"]
                usual = (manifests[-1].parent / "ggml-cpu.dll").read_text()
                started.append((args, runtime["platform"]["cpu_variants"], usual, runtime["files"]))
                return nullcontext(server)

            for setting, prefix, variants, content in (
                    ({}, [], CPU_VARIANTS, "normal"),
                    ({"SKIPPY_CI_EMULATOR": "qemu -cpu Old"}, ["qemu", "-cpu", "Old"], CPU_VARIANTS, "normal"),
                    ({"SKIPPY_CI_CPU_FALLBACK": "1"}, [], CPU_VARIANTS[1:], "not a library")):
                started = []
                with self.subTest(setting=setting), \
                        patch.dict(os.environ, {"SKIPPY_CI_MODEL": str(model), **setting}), \
                        patch.object(ci_smoke, "verify_product", side_effect=unpack), \
                        patch.object(ci_smoke, "model_digest", return_value=""), \
                        patch.object(ci_smoke, "completion", return_value={}), \
                        patch.object(ci_smoke, "require_refusal") as control, \
                        patch.object(ci_smoke, "start", side_effect=start), patch.object(ci_smoke, "stop"), \
                        patch.object(ci_smoke.artifacts, "source", return_value=""), \
                        patch.object(ci_smoke.artifacts, "digest", side_effect=lambda path: path.name):
                    ci_smoke.smoke({}, {"id": "linux-x86_64-cpu", "backend": "cpu"}, product_input)
                (args, used, usual, files), = started
                self.assertEqual(args[:len(prefix)], prefix)
                self.assertTrue(args[len(prefix)].endswith("skippy"))
                self.assertEqual((used, usual), (variants, content))
                self.assertEqual(files, {"ggml-cpu.dll": "normal" if content == "normal" else "ggml-cpu.dll"})
                self.assertEqual(control.called, "SKIPPY_CI_EMULATOR" in setting)
                if control.called:
                    self.assertEqual(args[args.index("--microbatch-size") + 1], "16")
                    self.assertEqual(args[args.index("--startup-timeout-secs") + 1], "600")
                    self.assertEqual(control.call_args.args[0], args)
                    self.assertEqual(control.call_args.args[-1], product_input / "evidence")
                else:
                    self.assertNotIn("--microbatch-size", args)
                    self.assertNotIn("--startup-timeout-secs", args)

    def test_an_emulated_cpu_must_refuse_the_package_without_the_older_library(self):
        """The stand-in server refuses, starts, or crashes when the manifest names no CPU builds."""
        refusal = "print('CPU features this machine lacks: AVX2, FMA'); sys.exit(1)"
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            ci_smoke.artifacts.write_json(manifest, {"runtime": {"platform": {"cpu_variants": CPU_VARIANTS}}})
            packaged = manifest.read_bytes()
            for without, accepted in ((refusal, True), ("sys.exit(0)", False), ("os.abort()", False),
                                      ("print('port in use'); sys.exit(1)", False)):
                server = (f"import os, pathlib, sys\nif 'cpu_variants' in pathlib.Path({str(manifest)!r}).read_text():"
                          f"\n    print('has the variants'); sys.exit(1)\n{without}")
                with self.subTest(without=without):
                    check = nullcontext() if accepted else self.assertRaisesRegex(RuntimeError, "did not refuse")
                    with check:
                        ci_smoke.require_refusal([sys.executable, "-c", server], {}, Path(tmp), Path(tmp))
                    self.assertEqual(manifest.read_bytes(), packaged)
                    if accepted:
                        output = (Path(tmp) / "avx2-refusal.log").read_bytes()
                        self.assertIn(b"CPU features this machine lacks: AVX2", output)

    def test_refusal_timeout_keeps_partial_output_and_restores_the_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            ci_smoke.artifacts.write_json(manifest, {"runtime": {"platform": {"cpu_variants": CPU_VARIANTS}}})
            packaged = manifest.read_bytes()
            evidence = root / "evidence"
            evidence.mkdir()
            (evidence / "stdout.log").write_bytes(b"original smoke")
            for partial in (b"starting emulator\n\xff", None):
                timeout = subprocess.TimeoutExpired("qemu", 600, output=partial)
                with self.subTest(output=partial), patch.object(subprocess, "run", side_effect=timeout):
                    with self.assertRaisesRegex(RuntimeError, r"timed out after 600s.*avx2-refusal\.log"):
                        ci_smoke.require_refusal(["qemu"], {}, root, evidence)
                    self.assertEqual((evidence / "avx2-refusal.log").read_bytes(), partial or b"")
                    self.assertEqual((evidence / "stdout.log").read_bytes(), b"original smoke")
                    self.assertEqual(manifest.read_bytes(), packaged)


if __name__ == "__main__":
    unittest.main()
