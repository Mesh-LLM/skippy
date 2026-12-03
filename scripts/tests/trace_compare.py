"""Offline contracts for scripts/trace-compare.py on synthetic trace exports."""

import contextlib
import importlib.util
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from lib.trace_requests import summary
from lib.trace_spans import load
from lib.trace_steps import TERMS, fit, least_squares, solve

SCRIPTS = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "trace-compare"
BASE, CANDIDATE = FIXTURES / "base", FIXTURES / "candidate"


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


MAKE = module(FIXTURES / "make.py", "trace_compare_make")
CLI = module(SCRIPTS / "trace-compare.py", "trace_compare_cli")


def run_cli(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        CLI.main(list(argv))
    return out.getvalue()


def profiled_steps(directory, name):
    trace = load(directory)[name]
    return [s for s in trace.steps if s.start >= trace.requests[2].arrival]


class Fixtures(unittest.TestCase):
    def test_committed_files_are_what_the_generator_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            MAKE.make(tmp)
            for relative in ("base/lanes4.otlp.jsonl", "candidate/lanes4-arrival.otlp.jsonl"):
                self.assertEqual((Path(tmp) / relative).read_text(),
                                 (FIXTURES / relative).read_text(), relative)


class StepModel(unittest.TestCase):
    def test_fit_recovers_the_costs_the_trace_was_built_from(self):
        model = fit(profiled_steps(BASE, "lanes4"))
        for term, tolerance in (("fixed", 0.3), ("per_row", 0.3), ("per_row_per_1k_context", 0.1),
                                ("per_prompt_token", 0.005), ("per_prompt", 0.5),
                                ("mixed", 0.6), ("mixed_per_row", 0.3)):
            self.assertAlmostEqual(model["terms"][term], MAKE.COST[term], delta=tolerance, msg=term)
        self.assertIsNone(model["terms"]["per_extra_microbatch"])
        self.assertLess(model["residual_p95"], 0.5)

    def test_prompt_only_waves_estimate_micro_batches_and_leave_mixing_out(self):
        model = fit(profiled_steps(CANDIDATE, "lanes4-arrival"))
        self.assertAlmostEqual(model["terms"]["per_extra_microbatch"], 4.0, delta=0.6)
        self.assertAlmostEqual(model["terms"]["per_prompt"], 3.0, delta=0.6)
        self.assertIsNone(model["terms"]["mixed"])
        self.assertIsNone(model["terms"]["mixed_per_row"])
        self.assertGreater(model["multi_prompt_steps"], 0)

    def test_step_kinds_and_gpu_against_host_time(self):
        data = json.loads(run_cli("steps", str(BASE), "--json"))["lanes4"]
        kinds = data["kinds"]
        self.assertGreater(kinds["mixed"]["steps"], 0)
        self.assertEqual(kinds["mixed"]["prompts"], 1)
        self.assertEqual(kinds["decode-only"]["rows"], 4)
        group = data["groups"][0]
        self.assertAlmostEqual(group["gpu_p50"] / group["wall_p50"], 0.75, delta=0.05)
        self.assertAlmostEqual(group["host_p50"] / group["wall_p50"], 0.25, delta=0.05)

    def test_solver_reports_singular_systems(self):
        self.assertIsNone(solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]))
        coef, dropped = least_squares([[1.0, 0.0, 1.0], [1.0, 0.0, 2.0], [1.0, 0.0, 3.0]],
                                      [3.0, 5.0, 7.0])
        self.assertEqual(dropped, [1])
        self.assertAlmostEqual(coef[0], 1.0)
        self.assertAlmostEqual(coef[2], 2.0)
        self.assertEqual(len(TERMS), 8)


class Requests(unittest.TestCase):
    def test_wave_policy_trades_stall_for_first_token_and_gains_cache_hits(self):
        base = summary(load(BASE)["lanes4"])
        candidate = summary(load(CANDIDATE)["lanes4-arrival"])
        self.assertEqual((base["hits"], candidate["hits"]), (0, 4))
        self.assertGreater(base["stall_mean"], 5 * candidate["stall_mean"])
        self.assertAlmostEqual(base["admit_mean"], 0.2, places=1)
        self.assertGreater(candidate["tokens_per_s"], base["tokens_per_s"])

    def test_request_rows_carry_admission_wait_stall_and_first_token(self):
        rows = json.loads(run_cli("requests", str(BASE), "--json"))["lanes4"]["requests"]
        self.assertEqual(len(rows), 10)
        first = rows[0]
        for key in ("admit_ms", "wait_ms", "prompt_steps", "stall_ms", "first_token_ms", "hit"):
            self.assertIn(key, first)
        self.assertLessEqual(first["first_token_ms"], first["total_ms"])

    def test_skip_requests_leaves_out_warm_up(self):
        rows = json.loads(run_cli("requests", str(BASE), "--skip-requests", "5", "--json"))
        self.assertEqual(len(rows["lanes4"]["requests"]), 7)


class Compare(unittest.TestCase):
    def test_load_points_are_paired_by_name_and_suffix(self):
        text = run_cli("compare", str(BASE), str(CANDIDATE), "--suffix-b=-arrival",
                       "--name-a", "base", "--name-b", "wave")
        self.assertIn("| tokens per second |", text)
        self.assertIn("| cache hits | 0 of 10 | 4 of 10 |", text)
        self.assertIn("| per_extra_microbatch | not estimated |", text)

    def test_a_missing_load_point_is_said_not_skipped(self):
        text = run_cli("compare", str(BASE), str(CANDIDATE))
        self.assertIn("No load point named lanes4 in the second run", text)

    def test_tar_archive_reads_like_a_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "traces.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(BASE / "lanes4.otlp.jsonl", arcname="traces/lanes4.otlp.jsonl")
            self.assertEqual(summary(load(archive)["lanes4"]), summary(load(BASE)["lanes4"]))

    def test_empty_run_exits_with_a_message(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                run_cli("steps", tmp)
        self.assertIn("no trace files", str(raised.exception))


if __name__ == "__main__":
    sys.exit(unittest.main())
