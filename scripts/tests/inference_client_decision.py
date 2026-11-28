"""Prospective statistical decisions; no historical labels or hardware claims."""

import math
import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib.inference_client_decision import all_endpoints, critical_value, decide, paired_interval
from lib import inference_client_final as final
from lib.inference_client_report import render
from lib.ci_artifacts import digest, write_json
from lib import inference_client_registration as registration


def ci(low, high):
    return {"ci95": [low, high]}


def registered_design():
    design = final.registration()
    design["status"] = "registered"
    config = "qwen35-4b-standalone"
    placements = [{"role": "leader", "node": "offline fixture", "hostname": "offline fixture"}]
    nodes = {"leader": "offline fixture"}
    pilot = {"source_sha": "c" * 40, "baseline_sha": design["baseline_sha"],
             "configuration": config, "placements": placements}
    audit = {**pilot, "reserved_nodes": nodes, "independent_pairs": 8,
             "all_raw_quality_identity_gates": "verified", "summary": {"endpoints": [
                 {"shape": s, "metric": m, "paired_log_ratios": [0] * 8}
                 for s in range(3) for m in ("ttft_ms", "tpot_ms", "request_tok_s")]}}
    refs = {}
    for name, document in (("pilot", pilot), ("audit", audit)):
        path = final.ROOT / (name + ".json")
        write_json(path, document)
        refs[name] = {"path": path.name, "sha256": digest(path)}
    plan = {"status": "feasible", "method": "balanced-order-minimum-df-t-simulation-v1",
            "eligible_for_registration": True, "configuration": config, "baseline_sha": design["baseline_sha"],
            "pilot_source_sha": pilot["source_sha"], "placements": placements, "reserved_nodes": nodes,
            "pilot_receipt_sha256": refs["pilot"]["sha256"], "independent_audit_sha256": refs["audit"]["sha256"],
            "pairs_per_phase": 16, "estimated_duration_s": 7200,
            "maximum_duration_s": 14400, "scenarios": [
                {"candidate_loss": loss, "ab_sd_factor": factor, "modeled_joint_power_lower_bound": .95}
                for loss in (0, .005) for factor in (1, 1.5, 2)]}
    design["configurations"][config].update(pairs_per_phase=16, planning_evidence=plan,
                                          placements=placements, reserved_nodes=nodes, power_receipts=refs)
    return design


class DecisionTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(final, "ROOT", Path(directory)))
        self.enterContext(patch.object(registration, "validate_simulation", return_value=None))

    def test_exact_equality_is_a_precise_within_tolerance_result(self):
        interval = paired_interval([0] * 8)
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

    def test_interval_preserves_pairs_and_does_not_multiply_nested_requests(self):
        values = [math.log(v) for v in (.99, 1, 1.01, 1.02, .98, 1.01, 1, .99)]
        first = paired_interval(values)
        self.assertEqual(first, paired_interval(values))
        self.assertEqual(first["independent_pairs"], 8)
        self.assertLess(first["ci95"][0], first["ratio"])
        self.assertGreater(first["ci95"][1], first["ratio"])
        with self.assertRaises(ValueError):
            paired_interval([0, 0, 0])

    def test_constant_position_penalty_is_cancelled_in_balanced_order_means(self):
        penalty = math.log(1.06)
        result = paired_interval([penalty, -penalty] * 8)
        self.assertEqual(result["ratio"], 1)
        self.assertEqual(result["ci95"], [1, 1])
        with self.assertRaisesRegex(ValueError, "strata"):
            paired_interval([0] * 8, orders=["ab"] * 8)

    def test_minimum_df_criticals_match_independent_student_tables(self):
        # NIST's 0.975 column, rounded to three decimals; includes both parity
        # branches of the production integral recurrence and its extreme df=1.
        for df, expected in ((1, 12.706), (2, 4.303), (3, 3.182), (7, 2.365),
                             (9, 2.262), (11, 2.201)):
            self.assertLess(abs(critical_value(df) - expected), .0005)
        for df in (0, True, 1.5, 4, 30, 50_001):
            with self.assertRaises(ValueError):
                critical_value(df)

    def test_unequal_variances_use_unpooled_se_and_minimum_stratum_df(self):
        logs = [value for pair in zip([0, .01, .02, .03], [0, -.02, -.04, -.06]) for value in pair]
        result = paired_interval(logs)
        # Independent hand calculation: df=3, mean=-.0075, SE=sqrt(1/19200).
        half = 3.182447 * math.sqrt(1 / 19200)
        self.assertEqual(result["degrees_of_freedom"], 3)
        self.assertAlmostEqual(math.log(result["ci95"][0]), -.0075 - half, places=12)
        self.assertAlmostEqual(math.log(result["ci95"][1]), -.0075 + half, places=12)
        shifted = paired_interval([v + (.1 if i % 2 == 0 else -.1) for i, v in enumerate(logs)])
        for before, after in zip(result["ci95"], shifted["ci95"]):
            self.assertAlmostEqual(before, after, places=12)

    def test_one_zero_variance_order_retains_the_other_orders_uncertainty(self):
        result = paired_interval([v for pair in zip([0] * 8, [0, .01] * 4) for v in pair])
        self.assertEqual(result["within_order_log_variances"][0], 0)
        self.assertGreater(result["log_standard_error"], 0)
        self.assertFalse(result["degenerate_estimated_se"])
        exact = paired_interval([0] * 16)
        self.assertTrue(exact["degenerate_estimated_se"])
        self.assertEqual(exact["ci95"], [1, 1])

    def test_touching_loss_margin_does_not_establish_strict_non_regression(self):
        self.assertEqual(decide(ci(.98, 1), ci(1, 1), "higher")["claim_verdict"], "UNPROVEN")
        self.assertEqual(decide(ci(1, 1.02), ci(1, 1), "lower")["claim_verdict"], "UNPROVEN")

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
        tampered = copy.deepcopy(design)
        tampered["critical_values"]["7"] = 1.96
        with self.assertRaisesRegex(ValueError, "differs from registration"):
            final.schedule(design["baseline_sha"], "b" * 40, config, tampered)
        design["configurations"][config]["planning_evidence"]["status"] = "lease_shortfall"
        with self.assertRaisesRegex(ValueError, "exceeds the lease"):
            final.schedule(design["baseline_sha"], "b" * 40, config, design)
        design = registered_design()
        design["configurations"][config]["pairs_per_phase"] = 28
        with self.assertRaisesRegex(ValueError, "prospectively verified"):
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
                    "placements": design["configurations"][config]["placements"],
                    "builds": [{"role": "leader", **{name: {"stack_commit": sha, "cli_sha256": "c" * 64,
                                 "build_inputs": {"policy": policy}} for name, sha in (("main", baseline), ("candidate", candidate))}}],
                    "registration": design, "runs": []}
        for arm in final.schedule(baseline, candidate, config, design):
            phase_slow = 1.1 if arm["experiment"] == "client-ab" and arm["arm"] == "b" else 1
            evidence["runs"].append({**arm, "placements": evidence["placements"], "quality": "passed",
                                    "samples": {"client": {"status": "passed", "summaries": [
                                        {"shape": s, "ttft_ms": 100, "tpot_ms": 10, "request_tok_s": 50} for s in range(3)]},
                                        "framing": {f"r{r}-s{s}-measured": 128 for r in range(3) for s in range(3)},
                                        "input_tokens": {f"shape-{s}": 200 for s in range(3)}, "phases": [
                                            {"shape": s, "prefill_ms": 100 * phase_slow, "decode_ms": 200,
                                             "prompt_tokens": 200} for s in range(3)]}})
        result = final.summarize(evidence, design)
        self.assertEqual(result["claim_verdict"], "PASS")
        self.assertEqual(len(result["client_endpoints"]), 9)
        self.assertAlmostEqual(result["server_phase_diagnostics"][0]["ab"]["ratio"], 1.1)
        evidence["summary"] = result
        report = render(evidence)
        self.assertIn("Client non-regression claim: **PASS**", report)
        self.assertIn("1.1000 [1.1000, 1.1000]", report)
        self.assertIn("client pass does not prove server-phase non-regression", report)
        changed = copy.deepcopy(evidence)
        changed["runs"][0]["samples"]["framing"]["r0-s0-measured"] = 64
        result = final.summarize(changed, design)
        self.assertEqual(result["claim_verdict"], "UNPROVEN")
        self.assertTrue(any(r["comparison"] == "incompatible_event_framing" for r in result["client_endpoints"]))
        self.assertTrue(all(r["claim_verdict"] == "PASS" for r in result["client_endpoints"]
                            if r["metric"] == "tpot_ms" and r["shape"] != 0))
        changed = copy.deepcopy(evidence)
        changed["builds"][0]["main"]["stack_commit"] = candidate
        with self.assertRaisesRegex(ValueError, "source identity"):
            final.summarize(changed, design)

    def test_power_receipts_reject_wrong_baseline_configuration_or_tampering(self):
        for field, value in (("configuration", "other"), ("baseline_sha", "d" * 40)):
            design = registered_design()
            config = design["configurations"]["qwen35-4b-standalone"]
            config["planning_evidence"][field] = value
            with self.assertRaisesRegex(ValueError, "configuration or baseline"):
                final.schedule(design["baseline_sha"], "b" * 40, "qwen35-4b-standalone", design)
        design = registered_design()
        (final.ROOT / "pilot.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            final.schedule(design["baseline_sha"], "b" * 40, "qwen35-4b-standalone", design)


class ProductionFenceTests(unittest.TestCase):
    def test_actual_simulation_validation_is_required_before_any_real_final_admission(self):
        with self.assertRaisesRegex(ValueError, "not implemented; acquisition prohibited"):
            registration.validate_simulation({"method": "balanced-order-minimum-df-t-simulation-v1"})


if __name__ == "__main__":
    unittest.main()
