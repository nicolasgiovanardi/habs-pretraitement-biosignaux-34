"""Focused regression checks independent of real artifact labels."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.config import BATCH_PIPELINES, PupilConfig
from starting_notebooks.pupillometry.analysis import summarize
from starting_notebooks.pupillometry.data.loader import estimated_timestamps
from starting_notebooks.pupillometry.evaluation.artefact_reduction import jump_coverage
from starting_notebooks.pupillometry.processing.pipeline import clean_pupil
from starting_notebooks.pupillometry.processing.robust import curvature_error


class ResearchPipelineTests(unittest.TestCase):
    def test_affine_signal_has_no_curvature_on_irregular_grid(self):
        t = np.array([0., .1, .23, .31, .6])
        x = 4. + 2*t
        np.testing.assert_allclose(curvature_error(t, x)[1:-1], 0, atol=1e-14)

    def test_nine_declared_methods(self):
        self.assertEqual(len(BATCH_PIPELINES), 9)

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

    def test_participant_balanced_analysis_of_all_methods(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for participant in ("P001", "P002"):
                for method in BATCH_PIPELINES:
                    rows.append({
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
            self.assertEqual(len(result), 9)
            self.assertTrue((root / "analysis.md").is_file())
            self.assertTrue((root / "participant_summary.csv").is_file())
            self.assertEqual(
                result.loc[result.method.eq("mask_curvature"),
                           "retained_pct_participant_mean"].item(), 90.
            )

    def test_export_grid_is_not_hardware_time(self):
        times, rate, drift = estimated_timestamps(2., 11., 1001, 100.)
        self.assertEqual(times.size, 1001)
        self.assertAlmostEqual(rate, 1000/9)
        self.assertAlmostEqual(drift, 1.)


if __name__ == "__main__":
    unittest.main()
