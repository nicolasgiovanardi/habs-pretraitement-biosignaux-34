"""Regression tests for the independent masking competitor baselines."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.config import BATCH_PIPELINES, PupilConfig
from starting_notebooks.pupillometry.processing.pipeline import clean_eye, clean_pupil
from starting_notebooks.pupillometry.processing.competitors import (
    robust_loess_trend, loess_mask, kret_rejection_mask,
    binocular_disagreement_masks, _pad_large_gaps, _small_islands,
)


class CompetitorTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(1500) / 100.
        self.config = PupilConfig()
        self.s = 4 + .2 * np.sin(.5 * self.t)
        self.no = np.zeros(self.t.size, dtype=bool)

    def test_all_three_competitors_registered(self):
        for name in ("mask_binocular_disagreement", "mask_loess", "mask_kret_filter"):
            self.assertIn(name, BATCH_PIPELINES)

    def test_robust_loess_exact_on_affine_signal_uniform(self):
        x = 4 + .04*self.t
        trend = robust_loess_trend(self.t, x, ~self.no, .5)
        np.testing.assert_allclose(trend[30:-30], x[30:-30], atol=1e-9)

    def test_robust_loess_exact_on_affine_signal_irregular(self):
        t = self.t + .0002*np.sin(self.t*9)
        x = 4 + .07*t
        trend = robust_loess_trend(t, x, ~self.no, .5)
        np.testing.assert_allclose(trend[30:-30], x[30:-30], atol=1e-9)

    def test_loess_detects_outlier_not_clean_smooth_signal(self):
        x = self.s.copy()
        x[650] += 0.8
        m = loess_mask(self.t, x, self.no, self.config)
        self.assertTrue(m[650])
        self.assertFalse(m[200])
        self.assertEqual(m.dtype, np.dtype(bool))

    def test_kret_detects_spike_with_incremental_mask(self):
        x = self.s.copy()
        x[700] += .9
        m = kret_rejection_mask(self.t, x, self.no, self.config)
        self.assertTrue(m[700])
        self.assertFalse(m[200])

    def test_gap_padding_only_for_long_missing_sections(self):
        invalid = self.no.copy()
        invalid[500:510] = True  # 100ms > 75ms
        padded = _pad_large_gaps(self.t, invalid, .075, .05)
        self.assertTrue(padded[496])
        self.assertTrue(padded[513])
        self.assertFalse(padded[490])
        invalid = self.no.copy()
        invalid[500:502] = True
        self.assertTrue(np.array_equal(
            _pad_large_gaps(self.t, invalid, .075, .05), invalid))

    def test_island_rejection_only_for_short_separated_cluster(self):
        invalid = np.ones_like(self.no)
        invalid[50:100] = False
        invalid[120:123] = False
        invalid[200:260] = False
        rejected = _small_islands(self.t, invalid, .04, .05)
        self.assertTrue(rejected[121])
        self.assertFalse(rejected[70])
        self.assertFalse(rejected[210])

    def test_binocular_direct_disparity_localizes_unilateral_spike(self):
        left = self.s + .2
        right = self.s - .3
        a, b = binocular_disagreement_masks(
            self.t, left, right, self.no, self.no, self.config)
        self.assertFalse(a.any())
        self.assertFalse(b.any())
        left = left.copy()
        left[800] += .7
        a, b = binocular_disagreement_masks(
            self.t, left, right, self.no, self.no, self.config)
        self.assertTrue(a[800])
        self.assertFalse(b.any())

    def test_shared_spike_cancels_in_direct_disparity(self):
        left = self.s + .2
        right = self.s - .3
        left = left.copy()
        right = right.copy()
        left[800] += .9
        right[800] += .9
        a, b = binocular_disagreement_masks(
            self.t, left, right, self.no, self.no, self.config)
        self.assertFalse(a.any())
        self.assertFalse(b.any())

    def test_missing_contralateral_sample_prevents_localization(self):
        left = self.s + .2
        right = self.s - .3
        left = left.copy()
        left[800] += 1.1
        bad = self.no.copy()
        bad[800] = True
        a, b = binocular_disagreement_masks(
            self.t, left, right, self.no, bad, self.config)
        self.assertFalse(a[800])
        self.assertFalse(b[800])

    @patch("starting_notebooks.pupillometry.processing.pipeline.artefact_mask")
    def test_pipeline_dispatch_and_one_eye_rejection(self, artifact_mask):
        artifact_mask.side_effect = lambda t, x, config: np.zeros(len(t), bool)
        left = self.s.copy()
        left[650] += .8
        frame = pd.DataFrame({
            "time_s": self.t, "pupildiameter_left": left,
            "pupildiameter_right": self.s - .2,
        })
        for method in ("mask_loess", "mask_kret_filter",
                       "mask_binocular_disagreement"):
            out = clean_pupil(frame, method, self.config)
            self.assertTrue(out.left_flagged.iloc[650], method)
            self.assertFalse(out.right_flagged.iloc[650], method)
            self.assertTrue(np.isnan(out.pupildiameter_left.iloc[650]))
            self.assertTrue(np.isfinite(out.pupildiameter_right.iloc[650]))
            self.assertFalse(out.left_interpolated.any())
            self.assertFalse(out.right_interpolated.any())
        with self.assertRaisesRegex(ValueError, "Binocular mask requires both"):
            clean_eye(self.t, left, "mask_binocular_disagreement", self.config)

    def test_bad_configuration_rejected(self):
        with self.assertRaises(ValueError):
            PupilConfig(disagreement_window_s=0)
        with self.assertRaises(ValueError):
            PupilConfig(loess_span_s=-1)
        with self.assertRaises(ValueError):
            PupilConfig(kret_edge_pad_s=float("nan"))


if __name__ == "__main__":
    unittest.main()
