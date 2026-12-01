"""Offline checks for the nightly performance comparison's lanes, baseline and verdict."""

import json
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib import performance_nightly, performance_plan
from lib.performance_nightly import compared, lanes, matrix, previous, verdict

SCRIPT = str(Path(__file__).resolve().parents[1] / "inference-performance-nightly.py")
CANDIDATE, BASELINE, PIN = "a" * 40, "b" * 40, "c" * 40


def shipped():
    return performance_plan.read_json(performance_nightly.NIGHTLY)


class LaneTests(unittest.TestCase):
    def broken(self, change):
        value = shipped()
        change(value)
        with patch.object(performance_nightly, "read_json", return_value=value):
            with self.assertRaises(ValueError):
                lanes()

    def test_every_shipped_lane_plans_a_job_on_its_pinned_node(self):
        arm_list = performance_plan.arms(CANDIDATE, BASELINE, PIN)
        for lane in lanes():
            spec = performance_plan.job_spec("d" * 40, arm_list, [lane["model"]], lane["rounds"], lane["node"],
                                             lane["id"], trace=lane["trace"], backend=lane["backend"],
                                             servers=lane["servers"])
            self.assertEqual(spec["target"]["nodes"], [lane["node"]])

    def test_a_lane_is_one_pinned_model_on_a_node_of_its_own(self):
        def second(field, value):
            return lambda config: config["lanes"][1].update({field: value})

        first = shipped()["lanes"][0]
        for change in (second("id", first["id"]), second("node", first["node"]), second("id", "Metal Mini"),
                       second("backend", "space-heater"), second("model", "no-such-model"),
                       second("model", ["qwen35-4b", "qwen35-9b"]), second("node", "two nodes"),
                       second("servers", []), second("servers", ["no-such-server"]), second("servers", "lanes4"),
                       second("trace", "true"), second("rounds", 3),
                       lambda config: config["lanes"][0].pop("node"),
                       lambda config: config.update(rounds=performance_plan.MAX_ROUNDS + 1),
                       lambda config: config.update(rounds="3"),
                       lambda config: config.update(lanes=[]),
                       lambda config: config.update(schema_version=2)):
            self.broken(change)

    def test_a_lane_may_name_its_servers_and_a_trace_pass(self):
        value = shipped()
        value["lanes"][0].update(servers=["lanes4", "lanes4-pool32k"], trace=True)
        with patch.object(performance_nightly, "read_json", return_value=value):
            first = lanes()[0]
        self.assertEqual((first["servers"], first["trace"]), (["lanes4", "lanes4-pool32k"], True))
        row = matrix([first])["include"][0]
        self.assertEqual((row["servers"], row["trace"], row["rounds"]), ("lanes4,lanes4-pool32k", True, value["rounds"]))

    def test_the_matrix_gives_the_workflow_one_call_per_lane(self):
        rows = matrix(lanes())["include"]
        self.assertEqual([row["id"] for row in rows], [lane["id"] for lane in shipped()["lanes"]])
        for row in rows:
            self.assertEqual(set(row), {"id", "backend", "node", "model", "servers", "trace", "rounds"})
            self.assertEqual((row["servers"], row["trace"]), ("", False))
        json.dumps(rows)


class BaselineTests(unittest.TestCase):
    def run_record(self, **overrides):
        return {"id": 7, "conclusion": "success", "head_branch": "main", "event": "schedule",
                "head_sha": BASELINE, **overrides}

    def test_the_baseline_is_the_last_successful_nightlys_commit_on_main(self):
        newer = self.run_record(id=9, head_sha=PIN)
        self.assertEqual(previous([newer, self.run_record()], 11), PIN)
        self.assertEqual(previous([newer, self.run_record()], 9), BASELINE)
        self.assertEqual(previous([self.run_record(event="workflow_dispatch")], 11), BASELINE)
        for skipped in ({"conclusion": "failure"}, {"conclusion": None}, {"head_branch": "feature"},
                        {"event": "pull_request"}, {"head_sha": "abc"}, {"head_sha": None}):
            self.assertIsNone(previous([self.run_record(**skipped)], 11))
        self.assertIsNone(previous([], 11))

    def test_a_night_compares_commits_or_measures_noise_or_measures_nothing(self):
        self.assertEqual(compared(CANDIDATE, BASELINE, False), (BASELINE, "commits"))
        self.assertEqual(compared(CANDIDATE, CANDIDATE, False), (CANDIDATE, "unchanged"))
        self.assertEqual(compared(CANDIDATE, None, False), (CANDIDATE, "noise"))
        for found in (BASELINE, CANDIDATE, None):
            self.assertEqual(compared(CANDIDATE, found, True), (CANDIDATE, "noise"))
        with self.assertRaises(ValueError):
            compared("main", BASELINE, False)

    def test_plan_hands_the_workflow_its_commits_and_lanes(self):
        plan = run_path(SCRIPT)["plan"]
        asked = []

        def github(path):
            asked.append(path)
            return {"workflow_runs": [self.run_record()]}

        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            environment = {"GITHUB_SHA": CANDIDATE, "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ID": "11",
                           "GITHUB_OUTPUT": str(output)}
            with patch.dict(plan.__globals__, github=github), patch.dict("os.environ", environment):
                plan()
                written = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
                with patch.dict("os.environ", GITHUB_REF="refs/heads/feature"):
                    with self.assertRaisesRegex(ValueError, "main"):
                        plan()
        self.assertEqual(asked[0], "repos/Mesh-LLM/skippy/actions/workflows/inference-performance-nightly.yml/runs"
                                   "?branch=main&status=success&per_page=20")
        self.assertEqual((written["candidate"], written["baseline"], written["mode"]),
                         (CANDIDATE, BASELINE, "commits"))
        self.assertEqual(json.loads(written["matrix"]), matrix(lanes()))


class VerdictTests(unittest.TestCase):
    def test_a_night_passes_only_when_every_lane_measured_or_main_has_not_moved(self):
        def passed(mode, **results):
            return verdict(mode, results)[0]

        self.assertTrue(passed("commits", plan="success", measure="success"))
        self.assertTrue(passed("noise", plan="success", measure="success"))
        self.assertTrue(passed("unchanged", plan="success", measure="skipped"))
        for mode, plan, measure in (("commits", "failure", "success"), ("", "success", "success"),
                                    ("commits", "success", "failure"), ("commits", "success", "cancelled"),
                                    ("noise", "success", "skipped"), ("commits", "success", "")):
            self.assertFalse(passed(mode, plan=plan, measure=measure), (mode, plan, measure))
        self.assertFalse(passed("commits", plan="success"))


if __name__ == "__main__":
    unittest.main()
