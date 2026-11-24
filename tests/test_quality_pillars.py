"""Synthetic tests for the three clock-independent evaluation pillars."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.config import BATCH_PIPELINES
from starting_notebooks.pupillometry.evaluation.pillars import (
    window_availability, synthetic_gap_rows, synthetic_pulse_rows,
    summarize_preservation,
)


def fake_recording(n=2001):
    t = np.arange(n, dtype=float)/100
    frame = pd.DataFrame({
        "time_s": t,
        "pupildiameter_left": 4. + .001*t,
        "pupildiameter_right": 4. + .001*t,
    })
    rec = SimpleNamespace(
        participant="P001", task="artefact", samples=frame,
        path=Path("P001_day-1_task-artefact_multimodal.bdf"))
    retained = {method: {eye: np.ones(n, dtype=bool)
                         for eye in ("left", "right")}
                for method in BATCH_PIPELINES}
    return rec, retained


class ThreePillarTests(unittest.TestCase):
    def test_window_counts_and_contiguous_missingness(self):
        t = np.arange(1001)/100
        kept = np.ones(len(t), bool)
        kept[200:400] = False
        metrics = window_availability(t, kept)
        self.assertEqual(metrics["total_2s_windows"], 5)
        self.assertEqual(metrics["usable_2s_windows"], 4)
        self.assertAlmostEqual(metrics["usable_2s_window_pct"], 80)
        self.assertAlmostEqual(metrics["longest_missing_run_s"], 2.)
        # A 2-second final window contains 200 samples despite no t=10 endpoint.
        self.assertEqual(window_availability(t[:-1], kept[:-1])["total_2s_windows"], 5)

    def test_gaps_have_shared_panel_and_linear_zero_error(self):
        rec, retained = fake_recording()
        result = pd.DataFrame(synthetic_gap_rows(rec, retained))
        self.assertEqual(result.method.nunique(), 10)
        self.assertEqual(set(result.gap_duration_s), {0.1, 0.2})
        self.assertTrue((result.eligible_gaps > 0).all())
        self.assertTrue((result.reconstructed_gaps == result.eligible_gaps).all())
        self.assertTrue((result.reconstruction_rmse_mm < 1e-10).all())
        self.assertTrue((result.reconstruction_mae_mm < 1e-10).all())

    def test_missing_gap_sites_are_reported_not_fabricated(self):
        rec, retained = fake_recording(301)
        retained["mask_only"]["left"][:] = False
        result = pd.DataFrame(synthetic_gap_rows(rec, retained))
        selected = result[result.eye.eq("left")]
        self.assertTrue((selected.eligible_gaps == 0).all())
        self.assertTrue(selected.reconstruction_rmse_mm.isna().all())

    @patch("starting_notebooks.pupillometry.evaluation.pillars.clean_pupil")
    def test_smooth_pulse_detects_overrejection(self, cleaner):
        def fake_clean(frame, method, config):
            output = frame.copy()
            if method == "mask_curvature":
                for eye in ("left", "right"):
                    key = f"pupildiameter_{eye}"
                    output.loc[output[key] > 4.1, key] = np.nan
            return output
        cleaner.side_effect = fake_clean
        rec, retained = fake_recording()
        result = pd.DataFrame(synthetic_pulse_rows(rec, retained, config=None))
        self.assertEqual(result.method.nunique(), 10)
        self.assertTrue((result.injected_pulses > 0).all())
        self.assertTrue((result[result.method.eq("raw")].new_pulse_rejection_pct == 0).all())
        self.assertTrue((result[result.method.eq("raw")].amplitude_mae_mm < 1e-6).all())
        bad = result[result.method.eq("mask_curvature")]
        self.assertTrue((bad.new_pulse_rejection_pct > 0).all())
        self.assertTrue((bad.amplitude_mae_mm > 0).all())

    def test_grouping_uses_participants_not_individual_samples(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            pd.DataFrame({
                "method": BATCH_PIPELINES,
                "retained_pct_participant_mean": 90.,
                "residual_discontinuity_rate_per_min_participant_mean": 2.,
                "jump_coverage_pct_participant_mean": 80.,
            }).to_csv(out/"comparison.csv", index=False)
            gap = [dict(participant=p, method=m, gap_duration_s=d,
                        eligible_gaps=2, reconstructed_gaps=1, scored_samples=10,
                        squared_error_sum=(.1 if p == "P001" else .4),
                        absolute_error_sum=(1. if p == "P001" else 2.))
                   for m in BATCH_PIPELINES for d in (.1, .2)
                   for p in ("P001", "P002")]
            pd.DataFrame(gap).to_csv(out/"synthetic_gaps.csv", index=False)
            pulse = [dict(participant=p, method=m, baseline_valid_pulse_samples=100,
                          newly_rejected_pulse_samples=5,
                          baseline_valid_pulse_peaks=2, retained_pulse_peaks=1,
                          measurable_pulses=2, amplitude_abs_error_sum_mm=.1,
                          peak_time_abs_error_sum_s=.2)
                     for m in BATCH_PIPELINES for p in ("P001", "P002")]
            pd.DataFrame(pulse).to_csv(out/"synthetic_pulses.csv", index=False)
            summary = summarize_preservation(out)
            self.assertEqual(len(summary), len(BATCH_PIPELINES))
            self.assertAlmostEqual(summary.gap_100ms_success_pct_participant_mean.iloc[0], 50.)
            self.assertAlmostEqual(summary.new_pulse_rejection_pct_participant_mean.iloc[0], 5.)
            self.assertTrue((out/"three_pillars.csv").is_file())
            self.assertTrue((out/"three_pillars.md").is_file())


if __name__ == "__main__":
    unittest.main()
