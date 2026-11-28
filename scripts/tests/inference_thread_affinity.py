"""Offline scheduler selection/manipulation guards; no affinity changes on the host."""

import copy
import unittest
from unittest.mock import patch

from lib import inference_thread_affinity as affinity


def threads(ticks=0):
    return {100: {"comm": "skippy", "cpu_ticks": 0, "start_ticks": 1, "affinity": [0, 9]},
            101: {"comm": "skippy-iteratio", "cpu_ticks": 0, "start_ticks": 2, "affinity": [0, 9]},
            110: {"comm": "skippy-iteratio", "cpu_ticks": ticks, "start_ticks": 3, "affinity": [0, 9]}}


class AffinityTests(unittest.TestCase):
    def test_identifies_by_two_dominant_cpu_deltas_not_lowest_matching_tid(self):
        with patch.object(affinity.os, "sysconf", return_value=100):
            self.assertEqual(affinity.identify([(threads(0), threads(80)), (threads(80), threads(160))]), 110)
            bad = threads(160)
            bad[101]["cpu_ticks"] = 70
            with self.assertRaisesRegex(ValueError, "uniquely"):
                affinity.identify([(threads(0), threads(80)), (threads(80), bad)])

    def test_reused_tid_or_inconsistent_winner_is_not_an_identity(self):
        after = threads(80)
        after[110]["start_ticks"] = 999
        with self.assertRaises(ValueError):
            affinity.identify([(threads(), after), (threads(), threads(80))])

    def test_changes_only_target_mask_and_restores_stock(self):
        current = threads()
        def change(tid, mask):
            current[tid]["affinity"] = sorted(mask)
        with patch.object(affinity, "snapshot", side_effect=lambda pid: copy.deepcopy(current)), \
                patch.object(affinity.os, "sched_setaffinity", side_effect=change, create=True) as setter:
            controller = affinity.Affinity(100, 110, 9)
            result = controller.switch("pinned")
            self.assertEqual(result["after"][110]["affinity"], [9])
            self.assertEqual(result["after"][101]["affinity"], [0, 9])
            controller.switch("stock")
            controller.restore()
            self.assertEqual(current[110]["affinity"], [0, 9])
            self.assertTrue(all(call.args[0] == 110 for call in setter.call_args_list))

    def test_new_threads_inheriting_mask_invalidate_then_are_restored(self):
        current = threads()
        def change(tid, mask):
            current[tid]["affinity"] = sorted(mask)
        with patch.object(affinity, "snapshot", side_effect=lambda pid: copy.deepcopy(current)), \
                patch.object(affinity.os, "sched_setaffinity", side_effect=change, create=True):
            controller = affinity.Affinity(100, 110, 9)
            controller.switch("pinned")
            current[120] = {"comm": "helper", "cpu_ticks": 0, "start_ticks": 4, "affinity": [9]}
            with self.assertRaisesRegex(ValueError, "confounded"):
                controller.checked()
            controller.restore()
            self.assertEqual(current[120]["affinity"], [0, 9])
            self.assertEqual(current[110]["affinity"], [0, 9])

    def test_cannot_manipulate_a_reused_target(self):
        current = threads()
        with patch.object(affinity, "snapshot", side_effect=lambda pid: copy.deepcopy(current)):
            controller = affinity.Affinity(100, 110, 9)
            current[110]["start_ticks"] = 999
            with self.assertRaisesRegex(ValueError, "reused"):
                controller.checked()


if __name__ == "__main__":
    unittest.main()
