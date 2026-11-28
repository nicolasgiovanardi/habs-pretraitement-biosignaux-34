"""Synthetic checks for the post-CLEAR gaze correction."""
import unittest

import numpy as np
import pandas as pd

from src.experiments.gaze_residual import evaluate
from src.experiments.gaze_residual.runner import summarise


def synthetic(gaze_effect, seconds=240, rate=100, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * rate) / rate
    gx = 900 + 200 * np.sin(0.31 * t) + 60 * np.sin(1.7 * t)
    gy = 500 + 150 * np.cos(0.23 * t) + 40 * np.sin(2.3 * t)
    u, v = (gx - 900) / 150, (gy - 500) / 110
    physiology = 0.15 * np.sin(0.9 * t) + 0.05 * np.sin(2.9 * t)
    geometry = -gaze_effect * (u * u + 0.5 * v * v) + 0.02 * gaze_effect * u
    common = 4 + physiology + geometry
    left = common + rng.normal(0, 0.01, t.size)
    right = common - 0.1 + rng.normal(0, 0.01, t.size)
    left[1000:1040] = np.nan  # a rejected stretch stays missing
    return pd.DataFrame({"time_s": t, "gaze_x": gx, "gaze_y": gy,
                         "pupildiameter_left": left, "pupildiameter_right": right}), rate


class GazeResidualTests(unittest.TestCase):
    def test_correction_removes_held_out_gaze_effect(self):
        frame, rate = synthetic(gaze_effect=0.08)
        rows = evaluate(frame, rate)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertGreater(row["gaze_r2_clear"], 0.15)
            self.assertLess(row["gaze_r2_corrected"], row["gaze_r2_clear"] / 3)
            self.assertGreater(row["lr_r_corrected"], 0.9)

    def test_no_gaze_effect_removes_almost_nothing(self):
        frame, rate = synthetic(gaze_effect=0.0)
        for row in evaluate(frame, rate):
            self.assertLess(row["removed_variance_pct"], 5)

    def test_input_frame_is_not_modified(self):
        frame, rate = synthetic(gaze_effect=0.08)
        copy = frame.copy()
        evaluate(frame, rate)
        pd.testing.assert_frame_equal(frame, copy)

    def test_summary_counts_wins(self):
        frame, rate = synthetic(gaze_effect=0.08)
        rows = evaluate(frame, rate)
        for row in rows:
            row.update(participant="P000", recording="P000_day-1_task-emotion-video_multimodal",
                       clear_retained_pct=99.0)
        table, text = summarise(pd.DataFrame(rows))
        gaze = table.set_index("metric").loc["gaze_r2"]
        self.assertEqual(gaze.corrected_wins, 2)
        self.assertIn("GAZE ERROR AFTER CLEAR", text)


if __name__ == "__main__":
    unittest.main()
