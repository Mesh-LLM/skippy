"""Prospective statistical decisions; no historical labels or hardware claims."""

import math
import copy
import unittest

from lib.inference_client_decision import all_endpoints, decide, paired_interval
from lib import inference_client_final as final
from lib.inference_client_report import render


def ci(low, high):
    return {"ci95": [low, high]}


def registered_design():
    design = final.registration()
    design["status"] = "registered"
    plan = {"status": "feasible", "pairs_per_phase": 16, "estimated_duration_s": 7200,
            "maximum_duration_s": 14400, "scenarios": [
                {"candidate_loss": loss, "ab_sd_factor": factor, "modeled_joint_power_lower_bound": .95}
                for loss in (0, .005) for factor in (1, 1.5, 2)]}
    design["configurations"]["qwen35-4b-standalone"].update(pairs_per_phase=16, planning_evidence=plan)
    return design


class DecisionTests(unittest.TestCase):
    def test_exact_equality_is_a_precise_within_tolerance_result(self):
        interval = paired_interval([0] * 8, resamples=1000)
        self.assertEqual(interval["ci95"], [1, 1])
        for direction in ("higher", "lower"):
            result = decide(interval, interval, direction)
            self.assertEqual((result["claim_verdict"], result["comparison"]), ("PASS", "within_tolerance"))

    def test_material_boundaries_use_each_metric_native_direction(self):
        for interval, direction, verdict, comparison in (
                (ci(1.03, 1.04), "higher", "PASS", "material_improvement"),
                (ci(1.03, 1.04), "lower", "FAIL", "material_regression"),
                (ci(.96, .97), "higher", "FAIL", "material_regression"),
                (ci(.96, .97), "lower", "PASS", "material_improvement"),
                (ci(1.015, 1.025), "higher", "PASS", "non_regression"),
                (ci(1.015, 1.025), "lower", "UNPROVEN", "margin_unresolved"),
                (ci(.975, .985), "lower", "PASS", "non_regression"),
                (ci(.975, .985), "higher", "UNPROVEN", "margin_unresolved")):
            with self.subTest(interval=interval, direction=direction):
                result = decide(interval, ci(.999, 1.001), direction)
                self.assertEqual((result["claim_verdict"], result["comparison"]), (verdict, comparison))

    def test_width_and_biased_placebo_cannot_pass_even_when_point_estimate_is_a_tie(self):
        result = decide(ci(.98, 1.02), ci(.999, 1.001), "higher")
        self.assertEqual(result["comparison"], "insufficient_precision")
        for placebo in (ci(.989, 1), ci(1, 1.011), ci(1.02, 1.02)):
            self.assertEqual(decide(ci(1, 1), placebo, "higher")["comparison"], "invalid_calibration")
        # A placebo interval need not include exact equality to establish its
        # prospectively registered practical equivalence band.
        self.assertEqual(decide(ci(1, 1), ci(1.002, 1.004), "higher")["claim_verdict"], "PASS")
        self.assertEqual(decide(ci(.99, 1.01), ci(1, 1), "higher")["claim_verdict"], "PASS")

    def test_clear_regression_is_reported_even_when_interval_is_wide(self):
        result = decide(ci(.8, .95), ci(1, 1), "higher")
        self.assertEqual(result["claim_verdict"], "FAIL")
        self.assertFalse(result["precision_met"])

    def test_bootstrap_preserves_pairs_and_does_not_multiply_nested_requests(self):
        values = [math.log(v) for v in (.99, 1, 1.01, 1.02, .98, 1.01, 1, .99)]
        first = paired_interval(values, resamples=1000)
        self.assertEqual(first, paired_interval(values, resamples=1000))
        self.assertEqual(first["independent_pairs"], 8)
        self.assertLess(first["ci95"][0], first["ratio"])
        self.assertGreater(first["ci95"][1], first["ratio"])
        with self.assertRaises(ValueError):
            paired_interval([0, 0, 0], resamples=1000)

    def test_every_endpoint_must_pass_and_one_loss_cannot_be_outvoted(self):
        passed = decide(ci(.998, 1.002), ci(.999, 1.001), "higher")
        failed = decide(ci(.96, .97), ci(1, 1), "higher")
        unresolved = decide(ci(.975, .985), ci(1, 1), "higher")
        self.assertEqual(all_endpoints([passed] * 9), "PASS")
        self.assertEqual(all_endpoints([passed] * 8 + [unresolved]), "UNPROVEN")
        self.assertEqual(all_endpoints([passed] * 8 + [failed]), "FAIL")
        with self.assertRaises(ValueError):
            all_endpoints([passed])

    def test_final_acquisition_refuses_unregistered_count_and_balances_every_pair(self):
        design = final.registration()
        config = "qwen35-4b-standalone"
        with self.assertRaisesRegex(ValueError, "registered before acquisition"):
            final.schedule(design["baseline_sha"], "b" * 40, config)
        design = registered_design()
        arms = final.schedule(design["baseline_sha"], "b" * 40, config, design)
        self.assertEqual(len(arms), 64)
        self.assertEqual(arms, final.schedule(design["baseline_sha"], "b" * 40, config, design))
        for block in range(16):
            selected = [a for a in arms if a["round"] == block]
            self.assertEqual({a["experiment"] for a in selected}, {"client-aa", "client-ab"})
            self.assertEqual([a["arm"] for a in selected], ["a", "b", "a", "b"] if block % 2 == 0 else ["b", "a", "b", "a"])
        self.assertEqual(sum(a["source_sha"] == "b" * 40 for a in arms), 16)
        design["configurations"][config]["planning_evidence"]["status"] = "lease_shortfall"
        with self.assertRaisesRegex(ValueError, "exceeds the lease"):
            final.schedule(design["baseline_sha"], "b" * 40, config, design)
        design = registered_design()
        design["configurations"][config]["planning_evidence"]["scenarios"][0]["modeled_joint_power_lower_bound"] = float("nan")
        with self.assertRaisesRegex(ValueError, "power plan"):
            final.schedule(design["baseline_sha"], "b" * 40, config, design)

    def test_final_summary_reports_phase_losses_without_changing_client_scope(self):
        design = registered_design()
        config = "qwen35-4b-standalone"
        baseline, candidate = design["baseline_sha"], "b" * 40
        policy = {"cargo_profile": "release", "native_link": "static"}
        evidence = {"schema_version": 1, "protocol": design["protocol"],
                    "source_sha": candidate, "baseline_sha": baseline, "configuration": config,
                    "placements": [{"role": "leader", "node": "offline fixture"}],
                    "builds": [{"role": "leader", **{name: {"stack_commit": sha, "cli_sha256": "c" * 64,
                                 "build_inputs": {"policy": policy}} for name, sha in (("main", baseline), ("candidate", candidate))}}],
                    "registration": design, "runs": []}
        for arm in final.schedule(baseline, candidate, config, design):
            phase_slow = 1.1 if arm["experiment"] == "client-ab" and arm["arm"] == "b" else 1
            evidence["runs"].append({**arm, "placements": evidence["placements"], "quality": "passed",
                                    "samples": {"client": {"status": "passed", "summaries": [
                                        {"ttft_ms": 100, "tpot_ms": 10, "request_tok_s": 50}] * 3},
                                        "framing": {"id": 128}, "input_tokens": {"shape-0": 200}, "phases": [
                                            {"prefill_ms": 100 * phase_slow, "decode_ms": 200, "prompt_tokens": 200}] * 3}})
        result = final.summarize(evidence, design, resamples=1000)
        self.assertEqual(result["claim_verdict"], "PASS")
        self.assertEqual(len(result["client_endpoints"]), 9)
        self.assertAlmostEqual(result["server_phase_diagnostics"][0]["ab"]["ratio"], 1.1)
        evidence["summary"] = result
        report = render(evidence)
        self.assertIn("Client non-regression claim: **PASS**", report)
        self.assertIn("1.1000 [1.1000, 1.1000]", report)
        self.assertIn("client pass does not prove server-phase non-regression", report)
        changed = copy.deepcopy(evidence)
        changed["runs"][0]["samples"]["framing"] = {"id": 64}
        result = final.summarize(changed, design, resamples=1000)
        self.assertEqual(result["claim_verdict"], "UNPROVEN")
        self.assertTrue(any(r["comparison"] == "incompatible_event_framing" for r in result["client_endpoints"]))
        changed = copy.deepcopy(evidence)
        changed["builds"][0]["main"]["stack_commit"] = candidate
        with self.assertRaisesRegex(ValueError, "source identity"):
            final.summarize(changed, design, resamples=1000)


if __name__ == "__main__":
    unittest.main()
