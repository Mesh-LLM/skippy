"""Necessary calibration bounds cannot turn an underpowered pilot into admission."""

import math
import unittest

from lib.inference_client_futility import mean_in_band_upper, screen


class FutilityTests(unittest.TestCase):
    def test_no_interval_can_exceed_the_center_in_band_probability(self):
        # Independent Simpson quadrature, rather than another CDF subtraction.
        for sd, n in ((.12578296626721047, 24), (.17651447964577716, 16)):
            a, b = (math.log(bound) * math.sqrt(n) / sd for bound in (.99, 1.01))
            steps, total = 1000, 0
            for i in range(steps + 1):
                x = a + (b - a) * i / steps
                total += (1 if i in (0, steps) else 2 if i % 2 == 0 else 4) * math.exp(-x * x / 2)
            expected = total * (b - a) / (3 * steps * math.sqrt(2 * math.pi))
            self.assertAlmostEqual(mean_in_band_upper(sd, n), expected + 1e-12, places=12)
        for sd in (.12578296626721047, .17651447964577716):
            bounds = [mean_in_band_upper(sd, n) for n in (16, 20, 24)]
            self.assertEqual(bounds, sorted(bounds))
            self.assertLess(max(bounds), .9)

    def test_degenerate_noise_is_not_positive_sizing_evidence(self):
        for sd in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                mean_in_band_upper(sd, 16)
        with self.assertRaisesRegex(ValueError, "audited"):
            screen({}, {"all_raw_quality_identity_gates": "missing"})
        # A necessary bound near one is not joint power or permission.
        self.assertAlmostEqual(mean_in_band_upper(.00001, 16), 1)


if __name__ == "__main__":
    unittest.main()
