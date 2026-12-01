"""Offline checks for the nightly performance comparison's lanes, baseline, evidence, regressions and verdict."""

import json
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib import performance_nightly, performance_plan
from lib.performance_arms import may_reject
from lib.performance_audit import audit
from lib.performance_nightly import (cells, compared, evidence, lane_report, lanes, markdown, matrix, night,
                                     previous, verdict)

SCRIPT = str(Path(__file__).resolve().parents[1] / "inference-performance-nightly.py")
CANDIDATE, BASELINE, PIN = "a" * 40, "b" * 40, "c" * 40
LANE = {"id": "metal-studio", "backend": "metal", "node": "n1", "model": "qwen35-4b", "servers": None,
        "trace": False, "rounds": 3}


def shipped():
    return performance_plan.read_json(performance_nightly.NIGHTLY)


def admitted(servers=None, trace=False, baseline_reference=None):
    """A plan as `admit` writes it, for one model on the node n1."""
    return {"arms": performance_plan.arms(CANDIDATE, BASELINE, PIN, baseline_reference), "models": ["qwen35-4b"],
            "rounds": 3, "trace": trace, "servers": servers, "jobs": [{"label": "n1"}]}


def measured(plan, rate=None):
    """A record in which every arm measured every point each round, as its plan admitted: `rate`
    gives an arm's output tokens a second, and llama-server rejects what its pool cannot hold."""
    shape = performance_plan.scenario(plan.get("servers"))
    points = [(server, point) for server in shape["servers"] for point in server["points"]]
    samples = []
    for index in range(plan["rounds"]):
        for arm in plan["arms"]:
            for server, point in points:
                rejected = ({"requests": point["requests"], "failed": point["requests"], "cut_short": 0, "errors": []}
                            if may_reject(arm, server, point) else None)
                metrics = {"output_tok_s": (rate or {}).get(arm["label"], 100.0) + index, "ttft_ms_p50": 50.0 + index,
                           "itl_ms_p50": 10.0 + index, "output_tokens_mean": point["output_tokens"]}
                samples.append({"model": plan["models"][0], "round": index + 1, "arm": arm["label"],
                                "server": server["id"], "point": point["id"], "applied": {}, "unsupported": [],
                                "metrics": dict.fromkeys(metrics) if rejected else metrics, "rejected": rejected})
    record = {"host": {"node": "n1", "chip": "Apple M3 Ultra"}, "samples": samples}
    if plan["trace"]:
        record["diagnostic"] = {"samples": [{"point": point["id"]} for _, point in points]}
    return record


def rounds(arm, values, metric="output_tok_s"):
    return [{"model": "m", "server": "s", "point": "p", "arm": arm, "metrics": {metric: value}, "rejected": None}
            for value in values]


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


class AuditTests(unittest.TestCase):
    def test_a_job_that_measured_what_its_plan_admitted_holds(self):
        for plan in (admitted(), admitted(trace=True), admitted(servers=["lanes4", "lanes4-pool32k"]),
                     admitted(baseline_reference="d" * 40)):
            self.assertEqual(audit(plan, measured(plan), "n1"), [])

    def test_each_fault_is_named_once_however_many_rounds_repeat_it(self):
        def faults(change, node="n1", plan=admitted()):
            record = measured(plan)
            change(record)
            return audit(plan, record, node)

        def every(record, arm, point):
            return [sample for sample in record["samples"] if (sample["arm"], sample["point"]) == (arm, point)]

        def lacking(record):
            for sample in every(record, "baseline", "c4-short"):
                sample["unsupported"] = ["--kv-pool-tokens"]

        def short(record):
            for sample in every(record, "candidate", "c4-long-output"):
                sample["metrics"]["output_tokens_mean"] = 1900.5

        def unreported(record):
            every(record, "candidate", "c16-depth0")[0]["metrics"]["itl_ms_p50"] = None

        def refused(arm, point):
            def change(record):
                every(record, arm, point)[0]["rejected"] = {"requests": 8, "failed": 8, "cut_short": 0, "errors": []}
            return change

        self.assertEqual(faults(lambda record: None, node="n2"), ["it ran on n1, not the pinned n2"])
        self.assertEqual(faults(lambda record: record["samples"].pop()),
                         ["62 measured samples, not the 63 its arms, points and rounds make"])
        self.assertEqual(faults(lacking), ["baseline ran without --kv-pool-tokens"])
        self.assertEqual(faults(short),
                         ["candidate at c4-long-output wrote 1900.5 tokens a request, not the 2048 asked for"])
        self.assertEqual(faults(unreported), ["candidate at c16-depth0 is missing a metric"])
        self.assertEqual(faults(refused("candidate", "c16-depth4096")),
                         ["candidate at c16-depth4096 failed requests its pool could hold"])
        self.assertEqual(faults(refused("reference", "single-short")),
                         ["reference at single-short failed requests its pool could hold"])
        self.assertEqual(faults(lambda record: every(record, "candidate", "c4-short")[0].update(point="elsewhere")),
                         ["candidate at elsewhere is not a cell of the plan"])
        self.assertEqual(faults(lambda record: record.pop("diagnostic"), plan=admitted(trace=True)),
                         ["0 traced samples, not one for each of its 7 points"])


class RegressionTests(unittest.TestCase):
    slower = rounds("baseline", (100, 101, 99)) + rounds("candidate", (90, 91, 89))

    def only(self, samples, mode="commits"):
        found, = cells({"samples": samples}, mode)
        return found

    def test_a_cell_moves_only_past_the_tolerance_with_its_rounds_apart(self):
        slower = self.only(self.slower)
        self.assertEqual((slower["state"], slower["owner"]), ("regressed", "skippy"))
        self.assertAlmostEqual(slower["percent"], -10.0)
        faster = self.only(rounds("baseline", (100, 101, 99)) + rounds("candidate", (110, 111, 109)))
        self.assertEqual((faster["state"], faster["owner"]), ("improved", None))
        later = self.only(rounds("baseline", (100, 101, 99), "ttft_ms_p50")
                          + rounds("candidate", (110, 111, 109), "ttft_ms_p50"))
        self.assertEqual((later["state"], later["owner"]), ("regressed", "skippy"))
        level = self.only(rounds("baseline", (100, 101, 99)) + rounds("candidate", (100.5, 101.5, 99.5)))
        self.assertEqual(level["state"], "within")
        mixed = self.only(rounds("baseline", (90, 100, 110)) + rounds("candidate", (88, 95, 109)))
        self.assertEqual((mixed["state"], mixed["owner"]), ("uncertain", None))

    def test_two_arms_of_one_commit_measure_noise_and_never_a_regression(self):
        found = self.only(self.slower, "noise")
        self.assertEqual((found["state"], found["owner"]), ("noise", None))

    def test_a_regression_is_llama_cpps_when_the_pin_moved_and_llama_server_lost_as_much(self):
        old_pin = rounds("baseline-reference", (200, 201, 199))
        inherited = self.only(self.slower + old_pin + rounds("reference", (180, 181, 179)))
        self.assertEqual((inherited["state"], inherited["owner"]), ("regressed", "llama.cpp"))
        self.assertAlmostEqual(inherited["llama_percent"], -10.0)
        mostly_ours = self.only(self.slower + old_pin + rounds("reference", (194, 195, 193)))
        self.assertEqual(mostly_ours["owner"], "skippy")
        same_pin = self.only(self.slower + rounds("reference", (180, 181, 179)))
        self.assertEqual((same_pin["owner"], same_pin["llama_percent"]), ("skippy", None))

    def test_a_cell_an_arm_did_not_measure_and_a_metric_outside_the_headline_are_left_out(self):
        self.assertEqual(cells({"samples": rounds("candidate", (90, 91, 89))}, "commits"), [])
        rejected = [{**sample, "metrics": {"output_tok_s": None}, "rejected": {"requests": 8}}
                    for sample in rounds("baseline", (100, 101, 99))]
        self.assertEqual(cells({"samples": rejected + rounds("candidate", (90, 91, 89))}, "commits"), [])
        self.assertEqual(cells({"samples": rounds("baseline", (9, 9, 9), "request_per_s")
                                + rounds("candidate", (1, 1, 1), "request_per_s")}, "commits"), [])


class NightTests(unittest.TestCase):
    def write(self, directory, plan, record=None):
        directory.mkdir(parents=True)
        (directory / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        (directory / "jobs.json").write_text(json.dumps(["job_1"]), encoding="utf-8")
        if record is not None:
            (directory / "n1-performance.json").write_text(json.dumps(record), encoding="utf-8")

    def test_each_lane_reads_the_newest_attempt_that_uploaded_its_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("inference-performance-metal-studio-77-1", "inference-performance-metal-studio-77-2",
                         "inference-performance-metal-studio-78-9", "inference-performance-metal-77-3",
                         "nightly-inference-performance-77-1"):
                (root / name).mkdir()
            found = evidence(root, [LANE, {**LANE, "id": "cuda-spark"}], "77")
            self.assertEqual({lane: path.name for lane, path in found.items()},
                             {"metal-studio": "inference-performance-metal-studio-77-2"})
            self.assertEqual(evidence(root / "missing", [LANE], "77"), {})

    def test_a_night_counts_skippys_regressions_and_names_the_lanes_that_did_not_hold(self):
        plan = admitted()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            absent = lane_report(LANE, None, CANDIDATE, BASELINE, "commits")
            self.assertEqual((absent["checks"], absent["cells"]),
                             (["its job was not planned, or its evidence was not uploaded"], []))
            self.write(root / "unfinished", plan)
            unfinished = lane_report({**LANE, "id": "cuda-spark"}, root / "unfinished", CANDIDATE, BASELINE, "commits")
            self.assertEqual((unfinished["job"], unfinished["cells"]), ("job_1", []))
            self.assertIn("did not finish", unfinished["checks"][0])
            self.write(root / "held", plan, measured(plan, rate={"candidate": 80.0}))
            held = lane_report(LANE, root / "held", CANDIDATE, BASELINE, "commits")
            other = lane_report(LANE, root / "held", "e" * 40, BASELINE, "commits")
            quiet = lane_report(LANE, root / "held", CANDIDATE, BASELINE, "noise")
        self.assertEqual((held["checks"], held["host"], held["job"]), ([], "Apple M3 Ultra", "job_1"))
        # seven points, each with throughput, time to first token and time between tokens
        self.assertEqual(len(held["cells"]), 21)
        self.assertEqual({found["state"] for found in held["cells"] if found["metric"] == "output_tok_s"},
                         {"regressed"})
        self.assertEqual({found["state"] for found in held["cells"] if found["metric"] != "output_tok_s"}, {"within"})
        self.assertEqual(other["checks"], ["its plan is not tonight's commits and this lane's model"])

        report = night(CANDIDATE, BASELINE, "commits", [held, unfinished])
        self.assertEqual(report["totals"], {"lanes": 2, "unverified": 1, "cells": 21, "regressions": 7,
                                            "llama_regressions": 0, "improvements": 0, "uncertain": 0})
        json.dumps(report)
        text = markdown(report)
        for expected in ("**7 regressions in Skippy**", "## Regressions",
                         "| metal-studio | Apple M3 Ultra | qwen35-4b | c16-depth0 | Output throughput |",
                         "Regressed; round ranges do not overlap", "| Skippy |", "## Evidence", "| held |",
                         "did not finish"):
            self.assertIn(expected, text)
        for absent_text in ("http", "## Improvements", "## Spread"):
            self.assertNotIn(absent_text, text)

        noise = night(CANDIDATE, CANDIDATE, "noise", [quiet])
        self.assertEqual((noise["totals"]["regressions"], noise["totals"]["cells"]), (0, 21))
        text = markdown(noise)
        for expected in ("an A/A run", "## Spread of two equal builds", "-19.80%"):
            self.assertIn(expected, text)
        self.assertNotIn("## Regressions", text)

    def test_report_writes_the_nights_record_log_and_counts(self):
        report = run_path(SCRIPT)["report"]
        plan = admitted()
        with TemporaryDirectory() as directory:
            root, output = Path(directory) / "evidence", Path(directory) / "output"
            self.write(root / "inference-performance-metal-studio-11-1", plan,
                       measured(plan, rate={"candidate": 80.0}))
            environment = {"CANDIDATE": CANDIDATE, "BASELINE": BASELINE, "MODE": "commits", "GITHUB_RUN_ID": "11",
                           "GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": ""}
            with patch.dict(report.__globals__, lanes=lambda: [LANE]), patch.dict("os.environ", environment):
                report(root)
                with patch.dict("os.environ", MODE="unchanged"):
                    with self.assertRaises(ValueError):
                        report(root)
            written = json.loads((root / "nightly/nightly.json").read_text(encoding="utf-8"))
            log = (root / "nightly/nightly.md").read_text(encoding="utf-8")
            counts = output.read_text(encoding="utf-8").splitlines()
        self.assertEqual((written["candidate"], written["baseline"], written["mode"]), (CANDIDATE, BASELINE, "commits"))
        self.assertEqual(written["totals"]["regressions"], 7)
        self.assertIn("## Regressions", log)
        self.assertEqual(counts, ["regressions=7", "unverified=0"])


class VerdictTests(unittest.TestCase):
    clean = {"regressions": 0, "unverified": 0}

    def test_a_night_passes_only_when_every_lane_held_and_skippy_did_not_regress(self):
        def passed(mode, totals=None, **results):
            return verdict(mode, results, totals)[0]

        finished = {"plan": "success", "measure": "success", "report": "success"}
        self.assertTrue(passed("commits", self.clean, **finished))
        self.assertTrue(passed("noise", self.clean, **finished))
        self.assertTrue(passed("unchanged", plan="success", measure="skipped", report="skipped"))
        for mode, change in (("commits", {"plan": "failure"}), ("", {}), ("commits", {"measure": "failure"}),
                             ("commits", {"measure": "cancelled"}), ("noise", {"measure": "skipped"}),
                             ("commits", {"report": "failure"}), ("commits", {"report": "skipped"})):
            self.assertFalse(passed(mode, self.clean, **{**finished, **change}), (mode, change))
        self.assertFalse(passed("commits", None, **finished))
        self.assertFalse(passed("commits", {**self.clean, "regressions": 1}, **finished))
        self.assertFalse(passed("commits", {**self.clean, "unverified": 1}, **finished))
        self.assertIn("2 cell(s)", verdict("commits", finished, {**self.clean, "regressions": 2})[1])

    def test_the_verdict_step_fails_the_run_unless_the_report_handed_on_clean_counts(self):
        settle = run_path(SCRIPT)["settle"]
        environment = {"PLAN": "success", "MODE": "commits", "MEASURE": "success", "REPORT": "success",
                       "REGRESSIONS": "0", "UNVERIFIED": "0", "GITHUB_STEP_SUMMARY": ""}
        with patch.dict("os.environ", environment):
            settle()
            for change in ({"REGRESSIONS": "2"}, {"UNVERIFIED": "1"}, {"REGRESSIONS": ""}, {"REPORT": "failure"}):
                with patch.dict("os.environ", change):
                    with self.assertRaises(SystemExit):
                        settle()


if __name__ == "__main__":
    unittest.main()
