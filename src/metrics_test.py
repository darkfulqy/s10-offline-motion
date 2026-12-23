"""Synthetic data only; no ONNX, controller, or simulator imports."""

import unittest
import numpy as np
from indicators import paired, retreat, segments


class OfflineTest(unittest.TestCase):
    def trace(self):
        t = dict(
            motion=np.zeros((850, 3)),
            target=np.zeros((850, 3)),
            torque2=np.ones((850, 16)),
            peak=np.ones((850, 16)),
        )
        t["motion"][100:700, 1] = 0.05
        t["motion"][300:500, 1] = -0.05
        t["target"][:] = t["motion"]
        return t

    def test_starts_backward_and_repeats(self):
        d = retreat([-1, 2, -0.5, -0.5, 1, -0.75], 0.1)
        self.assertAlmostEqual(d["total_reverse"], 0.275)
        self.assertAlmostEqual(d["largest_drawdown"], 0.1)
        self.assertAlmostEqual(d["reverse_fraction"], 4 / 6)

    def test_signs_and_stop(self):
        t = self.trace()
        t["motion"][700:775, 1] = 0.1
        t["motion"][775:850, 1] = -0.1
        t["torque2"][800:850, 6] = 2.0
        s = segments(t, 100, 1)
        self.assertEqual(len(s["peak_by_transition"]), 4)
        self.assertEqual([a["largest_drawdown"] for a in s["segments"]], [0] * 3)
        self.assertAlmostEqual(s["stop_signed_body_integral"][1], 0.0)
        self.assertAlmostEqual(s["stop_absolute_body_integral"][1], 0.3)
        self.assertAlmostEqual(s["last_second_load_delta"][6], 1.0)

    def test_peaks_are_per_motor_and_include_reversal(self):
        a = self.trace()
        a["torque2"][100:700, 4] = 9.0
        b = self.trace()
        b["torque2"][100:700, 3] = 4.0
        b["peak"][300, 3] = 8.0
        c = paired(segments(a, 100, 1), segments(b, 100, 1), [50, 50, 50, 14] * 4)
        self.assertEqual(c["max_load_indices"], [4, 3])
        self.assertAlmostEqual(c["rms_delta"][3], 1.0)
        self.assertAlmostEqual(c["rms_delta"][4], -2.0)
        self.assertAlmostEqual(c["max_load_delta_ratio"], 1 / 3)
        self.assertAlmostEqual(c["worst_transition_delta_by_limit"], 0.5)

    def test_empty_or_incomplete(self):
        with self.assertRaises(ValueError):
            retreat([], 0.02)
        with self.assertRaises(ValueError):
            retreat([np.nan], 0.02)
        with self.assertRaises(ValueError):
            segments(self.trace(), 99, 1)
        with self.assertRaises(ValueError):
            segments(self.trace(), 101, 1)
        x = segments(self.trace(), 100, 1)
        with self.assertRaises(ValueError):
            paired(x, x, [0] * 16)

    def test_no_load(self):
        t = self.trace()
        t["torque2"][:] = 0
        x = segments(t, 100, 1)
        self.assertIsNone(paired(x, x, [1] * 16)["max_load_delta_ratio"])


if __name__ == "__main__":
    unittest.main()
