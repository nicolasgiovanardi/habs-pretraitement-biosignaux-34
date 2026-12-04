"""Synthetic checks for the post-CLEAR gaze correction."""
import unittest

import numpy as np
import pandas as pd

from src.experiments.gaze_residual import evaluate
from src.experiments.gaze_residual.correction import (
    correct_test_half, features, gaze_scaling, variance_reduction,
)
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
    def test_correction_removes_held_out_gaze_association(self):
        frame, rate = synthetic(gaze_effect=0.08)
        rows = evaluate(frame, rate)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertGreater(row["gaze_r2_raw_clear"], 0.15)
            self.assertLess(row["gaze_r2_raw_corrected"], row["gaze_r2_raw_clear"] / 3)
            self.assertLess(row["gaze_r2_corrected"], row["gaze_r2_clear"] / 3)
            self.assertGreater(row["lr_r_corrected"], 0.9)
            self.assertEqual(row["test_samples"], len(frame) // 2)
            self.assertEqual(row["analysis_rate_hz"], rate)

    def test_no_gaze_effect_removes_almost_nothing(self):
        frame, rate = synthetic(gaze_effect=0.0)
        for row in evaluate(frame, rate):
            self.assertLess(abs(row["variance_reduction_pct"]), 5)

    def test_input_frame_is_not_modified(self):
        frame, rate = synthetic(gaze_effect=0.08)
        copy = frame.copy()
        evaluate(frame, rate)
        pd.testing.assert_frame_equal(frame, copy)

    def test_training_correction_does_not_depend_on_test_outcomes(self):
        frame, rate = synthetic(gaze_effect=0.08)
        half = len(frame) // 2
        gx, gy = frame.gaze_x.to_numpy(), frame.gaze_y.to_numpy()
        X = features(gx, gy, gaze_scaling(gx[:half], gy[:half]))
        y = frame.pupildiameter_left.to_numpy()
        before, after, ok = correct_test_half(y, X, half, 5 * rate)
        altered = y.copy()
        altered[half:] += 0.8 * np.sin(np.arange(len(altered) - half) / 60)
        before2, after2, ok2 = correct_test_half(altered, X, half, 5 * rate)
        np.testing.assert_array_equal(ok, ok2)
        np.testing.assert_allclose((before - after)[ok], (before2 - after2)[ok2],
                                   atol=1e-12, rtol=0)

    def test_preserves_native_grid_and_missing_sample_mask(self):
        frame, rate = synthetic(gaze_effect=0.08)
        half = len(frame) // 2
        y = frame.pupildiameter_left.to_numpy(copy=True)
        y[half + 100:half + 140] = np.nan
        gx, gy = frame.gaze_x.to_numpy(copy=True), frame.gaze_y.to_numpy()
        gx[half + 200:half + 240] = np.nan
        X = features(gx, gy, gaze_scaling(gx[:half], gy[:half]))
        before, after, support = correct_test_half(y, X, half, 5 * rate)
        self.assertEqual(len(after), len(y) - half)
        np.testing.assert_array_equal(np.isfinite(before), np.isfinite(after))
        np.testing.assert_array_equal(before[~support], after[~support])
        self.assertFalse(support[200:240].any())
        self.assertTrue(np.isfinite(after[200:240]).all())

    def test_actual_variance_reduction(self):
        y = np.linspace(-1, 1, 100)
        self.assertAlmostEqual(variance_reduction(y, y / 2), 75)
        self.assertAlmostEqual(variance_reduction(y, 2 * y), -300)
        self.assertTrue(np.isnan(variance_reduction(np.ones(100), np.ones(100))))

    def test_participant_balanced_paired_summary(self):
        def row(participant, before, after, index):
            return dict(participant=participant, recording=f"{participant}_{index}",
                        gaze_r2_clear=before, gaze_r2_corrected=after,
                        gaze_r2_raw_clear=before, gaze_r2_raw_corrected=after,
                        roughness_clear=0.1, roughness_corrected=0.12,
                        lr_r_clear=0.8, lr_r_corrected=0.7,
                        variance_reduction_pct=10, clear_retained_pct=99)
        rows = [row("P001", 0.8, 0.2, i) for i in range(8)]
        rows += [row("P002", 0.2, 0.4, 0), row("P003", 0.9, np.nan, 0)]
        table, text = summarise(pd.DataFrame(rows))
        gaze = table.set_index("metric").loc["gaze_r2"]
        self.assertEqual(gaze.n_participants, 2)
        self.assertEqual(gaze.corrected_wins, 1)
        self.assertAlmostEqual(gaze.clear_median, 0.5)
        self.assertAlmostEqual(gaze.corrected_median, 0.3)
        self.assertAlmostEqual(gaze.median_paired_change, -0.2)
        self.assertTrue(pd.isna(table.set_index("metric").loc["roughness", "corrected_wins"]))
        self.assertIn("GAZE ASSOCIATION AFTER CLEAR", text)


if __name__ == "__main__":
    unittest.main()
