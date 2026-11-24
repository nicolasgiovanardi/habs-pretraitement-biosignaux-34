"""Unit tests for curvature ablations and scaling experiments."""
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.config import PupilConfig
from starting_notebooks.pupillometry.curvature_experiments import (
    THRESHOLDS_MM, local_linear_loo_score, artifact_sensitivity_rows,
    neighborhood_rows, noise_missingness_rows, sampling_rate_rows,
    split_participants, cohort_size_scaling, _aggregate_injections, _aggregate_noise,
)
from starting_notebooks.pupillometry.processing.robust import curvature_error


def recording(n=3001, fs=100):
    t = np.arange(n, dtype=float)/fs
    x = 4. + 0.03*t + 0.05*np.sin(2*np.pi*0.2*t)
    frame = pd.DataFrame({"time_s": t, "pupildiameter_left": x,
                          "pupildiameter_right": x})
    return SimpleNamespace(samples=frame, participant="P001", task="artefact",
                            path=Path("P001_demo.bdf")), t, x


class CurvatureExperimentTests(unittest.TestCase):
    def test_three_point_ablation_equals_production_curvature(self):
        t = np.array([0., .1, .23, .31, .6, .71, .9])
        x = 4 + 0.3*t + np.array([0., .01, .04, -.02, .03, .01, 0.])
        valid = np.ones(len(t), bool)
        np.testing.assert_allclose(
            local_linear_loo_score(t, x, valid, 3),
            curvature_error(t, x), equal_nan=True, atol=1e-12)

    def test_all_neighborhoods_preserve_affine_signals(self):
        t = np.array([0., .1, .23, .31, .6, .71, .9, 1.2, 1.4])
        x = 4. + 2.3*t
        valid = np.ones(len(t), bool)
        for window in (3, 5, 7, 9):
            score = local_linear_loo_score(t, x, valid, window)
            np.testing.assert_allclose(score[np.isfinite(score)], 0., atol=1e-12)

    def test_threshold_grid_contains_production_cutoff(self):
        self.assertIn(0.293, THRESHOLDS_MM)

    def test_artifact_grid_detects_large_impulse(self):
        rec, t, x = recording()
        valid = np.ones(len(t), bool)
        score = curvature_error(t, x)
        rows = artifact_sensitivity_rows(rec, "left", t, x, valid, score,
                                         PupilConfig(), max_sites=2)
        selected = [r for r in rows if r["shape"] == "impulse"
                    and r["amplitude_mm"] == 1.0]
        self.assertTrue(selected)
        self.assertTrue(all(r["detection_pct"] == 100. for r in selected))

    def test_neighborhoods_compare_at_matched_retention(self):
        rec, t, x = recording()
        valid = np.ones(len(t), bool)
        rows = neighborhood_rows(rec, "left", t, x, np.zeros(len(t), bool),
                                 valid, PupilConfig())
        feasible = [r for r in rows if r["feasible"]]
        self.assertTrue(feasible)
        for target in (97, 98, 99):
            vals = [r["retained_pct"] for r in feasible
                    if r["target_retention_pct"] == target]
            self.assertTrue(vals)
            self.assertLess(max(vals)-min(vals), 0.1)

    def test_noise_missingness_is_reproducible(self):
        rec, t, x = recording()
        valid = np.ones(len(t), bool)
        a = noise_missingness_rows(rec, "left", t, x, valid, PupilConfig(),
                                   replicates=2, seed=123)
        b = noise_missingness_rows(rec, "left", t, x, valid, PupilConfig(),
                                   replicates=2, seed=123)
        self.assertEqual(a, b)
        self.assertEqual({r["perturbation"] for r in a},
                         {"gaussian_noise", "random_missingness", "contiguous_gap"})

    def test_sampling_rate_reports_both_threshold_strategies(self):
        rec, t, x = recording(n=4001, fs=200)
        rows = sampling_rate_rows(rec, "left", t, x, np.ones(len(t), bool), PupilConfig())
        self.assertTrue(rows)
        self.assertEqual({r["threshold_strategy"] for r in rows}, {"fixed", "dt_squared"})
        self.assertTrue(all(r["target_rate_hz"] < r["original_rate_hz"] for r in rows))

    def test_participant_split_is_deterministic_and_disjoint(self):
        participants = [f"P{i:03d}" for i in range(30)]
        dev1, test1 = split_participants(participants, seed=7)
        dev2, test2 = split_participants(participants, seed=7)
        self.assertEqual(dev1, dev2)
        self.assertEqual(test1, test2)
        self.assertFalse(dev1 & test1)
        self.assertEqual(dev1 | test1, set(participants))

    def test_injection_aggregation_preserves_event_denominators(self):
        rows = [
            dict(participant="P001", recording="r1", eye="left", shape="impulse",
                 amplitude_mm=.5, duration_s=.01, sign=1, eligible_events=2,
                 detected_events=1, center_lost=1, affected_samples=2,
                 affected_rejected=1, neighbor_samples=4, neighbor_rejected=1),
            dict(participant="P001", recording="r2", eye="left", shape="impulse",
                 amplitude_mm=.5, duration_s=.01, sign=1, eligible_events=2,
                 detected_events=2, center_lost=2, affected_samples=2,
                 affected_rejected=2, neighbor_samples=4, neighbor_rejected=0),
        ]
        result = _aggregate_injections(rows)[0]
        self.assertEqual(result["recordings"], 2)
        self.assertEqual(result["eligible_events"], 4)
        self.assertEqual(result["detected_events"], 3)
        self.assertAlmostEqual(result["detection_pct"], 75.)

    def test_noise_aggregation_recomputes_rates_from_counts(self):
        rows = [
            dict(participant="P001", recording="r1", eye="left",
                 perturbation="random_missingness", level=.1,
                 level_unit="fraction", replicate=0, original_valid_samples=100,
                 available_samples=90, missing_samples=10, score_eligible_samples=80,
                 curvature_rejected_samples=8, retained_samples=82),
            dict(participant="P001", recording="r2", eye="left",
                 perturbation="random_missingness", level=.1,
                 level_unit="fraction", replicate=0, original_valid_samples=100,
                 available_samples=90, missing_samples=10, score_eligible_samples=80,
                 curvature_rejected_samples=8, retained_samples=82),
        ]
        result = _aggregate_noise(rows)[0]
        self.assertEqual(result["original_valid_samples"], 200)
        self.assertAlmostEqual(result["score_eligible_pct"], 100*160/180)
        self.assertAlmostEqual(result["curvature_rejection_pct"], 10.)
        self.assertAlmostEqual(result["retained_of_original_valid_pct"], 82.)

    def test_cohort_scaling_uses_participant_subsamples(self):
        rows = [dict(participant=f"P{i:03d}", threshold_mm=.293,
                     observed_samples=100, retained_samples=97,
                     raw_jump_episodes=10, covered_jump_episodes=i % 10,
                     residual_discontinuities=5, valid_pair_exposure_s=60.)
                for i in range(30)]
        result = cohort_size_scaling(rows, repeats=10, seed=5)
        self.assertTrue(result)
        self.assertEqual(result[-1]["participants"], 30)
        self.assertEqual(result[-1]["repeats"], 1)
        self.assertAlmostEqual(result[-1]["retained_pct_mean"], 97.)


if __name__ == "__main__":
    unittest.main()
