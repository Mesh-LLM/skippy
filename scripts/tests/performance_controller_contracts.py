"""Failure-path contracts for controlled comparison submission and evidence."""

import subprocess
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from lib.ci_artifacts import read_json, write_json

SCRIPT = Path(__file__).resolve().parents[1] / "inference-performance.py"


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.functions = run_path(str(SCRIPT))
        self.directory = self.enterContext(TemporaryDirectory())
        self.root = Path(self.directory)

    def test_cancel_continues_after_subprocess_auth_failure(self):
        ledger = self.root / "jobs.json"
        write_json(ledger, ["job_a", "job_b"])
        pilot = Mock()
        pilot.api.side_effect = [subprocess.CalledProcessError(1, "ssh-keygen"), {"status": "queued"}, {}]
        with self.assertRaisesRegex(RuntimeError, "job_a"):
            self.functions["cancel"](pilot, ledger)
        self.assertEqual(pilot.api.call_args.args, ("POST", "/v1/jobs/job_b/cancel"))

    def test_pending_submission_replays_same_key_after_accepted_response_is_lost(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"jobs": [{"spec": {"name": "test"}, "label": "host"}]})
        for failure in (KeyboardInterrupt("cancelled"), RuntimeError("lost response")):
            with self.subTest(failure=type(failure).__name__):
                pilot = Mock()
                pilot.api.side_effect = [failure, {"id": "job_a"}, {"status": "queued"}, {}]
                with patch.dict(dispatch.__globals__, Pilot=lambda: pilot):
                    with self.assertRaises(type(failure)):
                        dispatch(self.root)
                calls = pilot.api.call_args_list
                self.assertEqual(calls[0].args, calls[1].args)
                self.assertEqual(calls[-1].args, ("POST", "/v1/jobs/job_a/cancel"))
                self.assertEqual(read_json(self.root / "jobs.json")[0]["id"], "job_a")

    def test_subprocess_cleanup_failure_preserves_original_dispatch_error(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"jobs": [{"spec": {}, "label": "host"}]})
        pilot = Mock(); pilot.api.side_effect = RuntimeError("original")
        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot,
                        cancel=Mock(side_effect=subprocess.TimeoutExpired("ssh-keygen", 5))):
            with self.assertRaisesRegex(RuntimeError, "original"):
                dispatch(self.root)

    def test_failed_ledger_replace_retains_pending_submission_for_recovery(self):
        save = self.functions["save_ledger"]
        ledger = self.root / "jobs.json"
        save(ledger, [{"id": None, "idempotency_key": "same-key", "spec": {}}])
        with patch.object(Path, "replace", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                save(ledger, [{"id": "job_a"}])
        self.assertIsNone(read_json(ledger)[0]["id"])

    def test_collection_failure_keeps_later_reports_and_writes_summary(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"pull_requests": {}, "jobs": [
            {"spec": {}, "label": "first"}, {"spec": {}, "label": "second"}]})
        pilot = Mock(); pilot.api.side_effect = [{"id": "job_a"}, {"id": "job_b"}]
        collect = Mock(side_effect=[OSError("missing artifact"), "second report retained"])
        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot,
                        wait=Mock(return_value={"status": "succeeded"}), collect=collect):
            with self.assertRaisesRegex(RuntimeError, "first: collection failed"):
                dispatch(self.root)
        self.assertEqual(collect.call_count, 2)
        summary = (self.root / "summary.md").read_text()
        self.assertIn("second report retained", summary)
        self.assertIn("first: collection failed: missing artifact", summary)

    def test_recovered_id_survives_failed_status_and_retry_does_not_create_again(self):
        ledger = self.root / "jobs.json"
        write_json(ledger, [{"id": None, "spec": {}, "idempotency_key": "same"}])
        pilot = Mock()
        pilot.api.side_effect = [{"id": "job_a"}, OSError("unavailable")]
        with self.assertRaisesRegex(RuntimeError, "job_a"):
            self.functions["cancel"](pilot, ledger)
        self.assertEqual(read_json(ledger)[0]["id"], "job_a")
        pilot.reset_mock(); pilot.api.side_effect = [{"status": "queued"}, {}]
        self.functions["cancel"](pilot, ledger)
        self.assertEqual(pilot.api.call_args_list[0].args, ("GET", "/v1/jobs/job_a"))

    def test_partial_archive_is_removed_before_route_fallback(self):
        from io import BytesIO
        download = self.functions["download"]
        pilot = Mock(); pilot.auth.return_value = "fake"
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.side_effect = [b"partial", OSError("truncated")]
        pilot.opener.open.side_effect = [response, OSError("missing"), OSError("missing")]
        target = self.root / "trace.tar.gz"
        with self.assertRaises(OSError):
            download(pilot, "run_a", "trace.tar.gz", target)
        self.assertEqual(list(self.root.iterdir()), [])
        pilot.opener.open.side_effect = None
        pilot.opener.open.return_value = BytesIO(b"complete")
        download(pilot, "run_a", "trace.tar.gz", target)
        self.assertEqual(target.read_bytes(), b"complete")
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_polling_failure_retains_finished_job_evidence_and_original_error(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"pull_requests": {}, "jobs": [
            {"spec": {}, "label": "first"}, {"spec": {}, "label": "second"}]})
        pilot = Mock(); pilot.api.side_effect = [{"id": "job_a"}, {"id": "job_b"}]
        collect = Mock(return_value="first evidence retained")
        cancel = Mock()
        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot, cancel=cancel, collect=collect,
                        wait=Mock(side_effect=[{"id": "job_a", "status": "succeeded"}, OSError("poll lost")])):
            with self.assertRaisesRegex(OSError, "poll lost"):
                dispatch(self.root)
        cancel.assert_called_once()
        collect.assert_called_once()
        self.assertIn("first evidence retained", (self.root / "summary.md").read_text())
        self.assertIn("poll lost", (self.root / "summary.md").read_text())

    def test_failed_job_keeps_its_logs_without_comparison(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"pull_requests": {}, "arms": [{"label": "candidate"}],
                                             "jobs": [{"spec": {}, "label": "host"}]})
        listing = {"artifacts": [{"key": "p/j/run_a/log/build-candidate.log"}]}
        pilot = Mock()
        pilot.api.side_effect = lambda method, route, *_: listing if route == "/v1/artifacts/run_a" else {"id": "job_a"}
        collect, download = Mock(), Mock()
        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot, collect=collect, download=download,
                        wait=Mock(return_value={"status": "failed", "runs": [{"id": "run_a"}]})):
            with self.assertRaisesRegex(RuntimeError, "host: failed"):
                dispatch(self.root)
        collect.assert_not_called()
        download.assert_called_once_with(pilot, "run_a", "build-candidate.log",
                                          self.root / "host-logs" / "build-candidate.log")

    def test_successful_collection_downloads_raw_aiperf_evidence(self):
        collect = self.functions["collect"]
        arms = [{"label": "baseline", "sha": "b"}]
        result = {"harness": "h", "arms": arms, "samples": [], "host": {"chip": "Mac"}}
        listing = {"artifacts": [{"key": "p/j/run_a/raw/aiperf.tar.gz"}, {"key": "p/j/run_a/raw/performance.json"}]}
        pilot = Mock()
        pilot.api.side_effect = lambda method, route, *_: listing if route == "/v1/artifacts/run_a" else result
        download = Mock()
        plan = {"harness": "h", "arms": arms, "trace": False, "committed_at": {}, "pull_requests": {}}
        with patch.dict(collect.__globals__, download=download, rows=lambda *_: [],
                        markdown=Mock(return_value="report")):
            collect(pilot, {"id": "job_a", "runs": [{"id": "run_a"}]}, plan, "host", self.root)
        download.assert_called_once_with(pilot, "run_a", "aiperf.tar.gz", self.root / "host-aiperf.tar.gz")

    def test_a_failed_trace_pass_is_reported_while_a_failed_round_fails_the_job(self):
        step = self.functions["measure_step"]
        work = self.root / "work"
        (work / "built").mkdir(parents=True)
        (work / "models").mkdir()
        write_json(work / "built" / "candidate.json", {"label": "candidate"})
        write_json(work / "helps.json", {"candidate": "help"})
        write_json(work / "models" / "m.json", {"model": "m.gguf", "inputs": {}})
        write_json(self.root / "performance.json", {"samples": [], "diagnostic": {"samples": [], "failures": []}})
        plan = {"arms": [{"label": "candidate"}], "rounds": 1, "trace": True, "backend": "metal"}
        overrides = dict(native_plan=lambda: plan, scenario=lambda _: {"servers": [{"id": "s"}]},
                         measure=Mock(side_effect=RuntimeError("trace failed")), BUILT=work / "built",
                         HELPS=work / "helps.json", MODELS=work / "models", TRACES=work / "traces")
        with patch.dict(step.__globals__, **overrides), \
                patch.dict("os.environ", JIANYANG_ARTIFACT_DIR=str(self.root)):
            step("m", "candidate", "s")
            with self.assertRaisesRegex(RuntimeError, "trace failed"):
                step("m", "candidate", "s", 1)
        record = read_json(self.root / "performance.json")
        self.assertEqual((record["diagnostic"]["failures"], record["samples"]), (["m/s: trace failed"], []))


if __name__ == "__main__":
    unittest.main()
