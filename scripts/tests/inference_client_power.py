"""Power-planning model guards; synthetic fixtures never establish qualification."""

import copy
import unittest

from lib.inference_client_power import joint_power, plan, variance_miss_bound


def fixture(sd_scale=1):
    endpoints = [{"shape": shape, "metric": metric,
                  "paired_log_ratios": [v * sd_scale for v in (-.001, .001, -.002, .002, -.001, .001, -.002, .002)]}
                 for shape in range(3) for metric in ("ttft_ms", "tpot_ms", "request_tok_s")]
    evidence = {"source_sha": "b" * 40, "baseline_sha": "a" * 40, "configuration": "fixture",
                "runs": [{"arm_duration_s": 60, "samples": {"samples": [{"e2e_ms": 10}] * 9}}] * 16}
    proof = {"source_sha": evidence["source_sha"], "baseline_sha": evidence["baseline_sha"],
             "configuration": "fixture", "independent_pairs": 8,
             "all_raw_quality_identity_gates": "verified", "summary": {"endpoints": endpoints}}
    return evidence, proof


class PowerTests(unittest.TestCase):
    def test_variance_bound_accounts_for_all_nine_small_pilot_estimates(self):
        self.assertAlmostEqual(variance_miss_bound(), .021022385195764715)

    def test_count_meets_all_registered_loss_and_noise_sensitivities(self):
        evidence, proof = fixture()
        result = plan(evidence, proof)
        self.assertEqual(result["status"], "heuristic_only")
        self.assertFalse(result["eligible_for_registration"])
        self.assertEqual(result["pairs_per_phase"] % 2, 0)
        self.assertGreaterEqual(min(s["fixed_width_proxy_score"] for s in result["scenarios"]), .9)
        endpoints = proof["summary"]["endpoints"]
        if result["pairs_per_phase"] > 16:
            self.assertLess(joint_power(endpoints, result["pairs_per_phase"] - 2, .005, 2), .9)

    def test_noisy_data_reports_budget_shortfall_instead_of_weakening_gate(self):
        evidence, proof = fixture(5)
        result = plan(evidence, proof)
        self.assertEqual(result["status"], "lease_shortfall")
        self.assertGreater(result["estimated_duration_s"], 14400)
        self.assertGreaterEqual(min(s["fixed_width_proxy_score"] for s in result["scenarios"]), .9)

    def test_power_decreases_with_candidate_loss_and_increased_ab_variance(self):
        _, proof = fixture()
        endpoints = proof["summary"]["endpoints"]
        self.assertGreater(joint_power(endpoints, 40, 0, 1), joint_power(endpoints, 40, .005, 2))

    def test_missing_independent_audit_or_pairs_cannot_size_a_final_run(self):
        evidence, proof = fixture()
        for key, value in (("independent_pairs", 7), ("all_raw_quality_identity_gates", "pending")):
            altered = copy.deepcopy(proof)
            altered[key] = value
            with self.assertRaisesRegex(ValueError, "independently audited"):
                plan(evidence, altered)


if __name__ == "__main__":
    unittest.main()
