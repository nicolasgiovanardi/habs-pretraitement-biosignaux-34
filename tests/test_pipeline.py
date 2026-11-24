"""Focused regression checks independent of real artifact labels."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.config import BATCH_PIPELINES, PupilConfig
from starting_notebooks.pupillometry.analysis import summarize
from starting_notebooks.pupillometry.data.loader import estimated_timestamps
from starting_notebooks.pupillometry.evaluation.artefact_reduction import jump_coverage, quality_summary
from starting_notebooks.pupillometry.processing.pipeline import clean_pupil
from starting_notebooks.pupillometry.processing.robust import curvature_error


class ResearchPipelineTests(unittest.TestCase):
    def test_affine_signal_has_no_curvature_on_irregular_grid(self):
        t = np.array([0., .1, .23, .31, .6])
        x = 4. + 2*t
        np.testing.assert_allclose(curvature_error(t, x)[1:-1], 0, atol=1e-14)

    def test_ten_declared_methods(self):
        self.assertEqual(len(BATCH_PIPELINES), 10)

    @patch("starting_notebooks.pupillometry.processing.pipeline.artefact_mask")
    def test_raw_is_unchanged_and_curvature_rejects_spike(self, artefact_mask):
        artefact_mask.side_effect = lambda t, x, config: np.zeros(len(t), bool)
        t = np.arange(1000)/100.
        left = 4. + 0.02*t
        left[500] += .8
        frame = pd.DataFrame({
            "time_s": t,
            "pupildiameter_left": left,
            "pupildiameter_right": 4. - 0.01*t,
        })
        raw = clean_pupil(frame, "raw")
        cleaned = clean_pupil(frame, "mask_curvature")
        np.testing.assert_array_equal(raw.pupildiameter_left, left)
        self.assertTrue(cleaned.left_flagged.iloc[500])
        self.assertFalse(cleaned.right_flagged.iloc[500])
        self.assertTrue(np.isnan(cleaned.pupildiameter_left.iloc[500]))
        self.assertTrue(np.isnan(cleaned.pupil_mean_mm.iloc[500]))
        self.assertFalse(cleaned.left_interpolated.any())

    def test_jump_proxy_counts_episodes_not_ground_truth(self):
        t = np.arange(7, dtype=float)
        x = np.array([4., 4., 4., 5., 4., 4., 4.])
        removed = np.zeros(7, dtype=bool)
        removed[3] = True
        total, covered, pct = jump_coverage(t, x, 0.5, removed)
        self.assertEqual((total, covered, pct), (1, 1, 100.))

    @patch("starting_notebooks.pupillometry.processing.pipeline.artefact_mask")
    def test_quality_includes_detailed_recording_metrics(self, artefact_mask):
        artefact_mask.side_effect = lambda t, x, config: np.zeros(len(t), bool)
        t = np.arange(101, dtype=float)/100.
        x = np.full(len(t), 4.)
        x[50] += 1.
        frame = pd.DataFrame({
            "time_s": t,
            "pupildiameter_left": x,
            "pupildiameter_right": np.full(len(t), 4.),
        })
        rec = SimpleNamespace(samples=frame, path=Path("P001_test.bdf"),
                              participant="P001", task="artefact")
        raw = quality_summary(rec, clean_pupil(frame, "raw"), "raw", PupilConfig())
        masked = quality_summary(rec, clean_pupil(frame, "mask_curvature"),
                                 "mask_curvature", PupilConfig())
        left_raw, left_masked = raw[0], masked[0]
        self.assertEqual(left_raw["observed_samples"], 101)
        self.assertEqual(left_raw["retained_samples"], 101)
        self.assertEqual(left_raw["raw_jump_episodes"], 1)
        self.assertEqual(left_raw["covered_jump_episodes"], 0)
        self.assertEqual(left_masked["raw_jump_episodes"], 1)
        self.assertEqual(left_masked["covered_jump_episodes"], 1)
        for field in ("residual_discontinuity_rate_per_min", "evaluated_pair_duration_s",
                      "p95_abs_speed_mm_s", "speed_outlier_pct",
                      "rejected_observed_pct", "unchanged_retained_pct"):
            self.assertIn(field, left_masked)
        self.assertGreater(left_masked["rejected_observed_pct"], 0.)

    def test_participant_balanced_analysis_of_all_methods(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for participant in ("P001", "P002"):
                for method in BATCH_PIPELINES:
                    rows.append({
                        "residual_discontinuities": 2 if method == "raw" else 1,
                        "evaluated_pair_duration_s": 2.0,
                        "median_abs_speed_mm_s": 0.1 if method == "raw" else 0.05,
                        "p95_abs_speed_mm_s": 0.3 if method == "raw" else 0.2,
                        "unchanged_retained_pct": 100.0,
                        "participant": participant, "recording": participant + "_day-1",
                        "eye": "left", "method": method,
                        "observed_samples": 100,
                        "retained_samples": 100 if method == "raw" else 90,
                        "raw_jump_episodes": 10,
                        "covered_jump_episodes": 0 if method == "raw" else 5,
                    })
            pd.DataFrame(rows).to_csv(root / "quality.csv", index=False)
            pd.DataFrame(columns=["scenario", "method", "injection_sites",
                                  "newly_left_rejected", "newly_right_rejected",
                                  "newly_both_rejected", "newly_either_rejected"]
                        ).to_csv(root / "synthetic_probes.csv", index=False)
            result = summarize(root / "quality.csv", root / "synthetic_probes.csv", root)
            self.assertEqual(len(result), len(BATCH_PIPELINES))
            self.assertTrue((root / "analysis.md").is_file())
            self.assertTrue((root / "participant_summary.csv").is_file())
            self.assertEqual(
                result.loc[result.method.eq("mask_curvature"),
                           "retained_pct_participant_mean"].item(), 90.
            )
            row = result[result.method.eq("mask_curvature")].iloc[0]
            self.assertAlmostEqual(row.residual_discontinuity_rate_per_min_participant_mean, 30.)
            self.assertAlmostEqual(row.median_abs_speed_mm_s_participant_mean, .05)
            self.assertAlmostEqual(row.p95_abs_speed_mm_s_participant_mean, .2)
            self.assertIn("Residual jumps/min", (root / "analysis.md").read_text())

    def test_export_grid_is_not_hardware_time(self):
        times, rate, drift = estimated_timestamps(2., 11., 1001, 100.)
        self.assertEqual(times.size, 1001)
        self.assertAlmostEqual(rate, 1000/9)
        self.assertAlmostEqual(drift, 1.)


if __name__ == "__main__":
    unittest.main()
