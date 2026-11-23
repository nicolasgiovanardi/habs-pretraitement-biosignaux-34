"""Synthetic invariance and identifiable-artifact tests for binocular innovations."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.config import PupilConfig
from starting_notebooks.pupillometry.processing.binocular import (
    differential_innovation_masks,
)
from starting_notebooks.pupillometry.processing.pipeline import clean_eye, clean_pupil
from starting_notebooks.pupillometry.validation.binocular_probe import probe_recording


class DifferentialInnovationTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(1000) / 100.
        self.s = 4 + 0.3 * np.sin(2*self.t) + 0.2*np.cos(self.t**2/10)
        self.left = self.s + 0.2 + 0.01*self.t
        self.right = self.s - 0.3 - 0.03*self.t
        self.zero = np.zeros(len(self.t), dtype=bool)
        self.config = PupilConfig()

    def masks(self, left=None, right=None, t=None, invalid_left=None, invalid_right=None):
        return differential_innovation_masks(
            self.t if t is None else t,
            self.left if left is None else left,
            self.right if right is None else right,
            self.zero if invalid_left is None else invalid_left,
            self.zero if invalid_right is None else invalid_right,
            self.config,
        )

    def test_arbitrary_shared_nonlinear_signal_and_eye_affine_offsets_cancel(self):
        a, b = self.masks()
        self.assertFalse(a.any())
        self.assertFalse(b.any())

    def test_large_shared_spike_is_unidentifiable(self):
        l, r = self.left.copy(), self.right.copy()
        l[500] += 1.
        r[500] += 1.
        a, b = self.masks(l, r)
        self.assertFalse(a.any())
        self.assertFalse(b.any())

    def test_left_impulse_localized_without_false_rejection_of_right_eye(self):
        l = self.left.copy()
        l[500] += 0.8
        a, b = self.masks(l, self.right)
        self.assertTrue(a[500])
        self.assertFalse(a[499])
        self.assertFalse(a[501])
        self.assertFalse(b.any())

    def test_right_impulse_localized_without_false_rejection_of_left_eye(self):
        r = self.right.copy()
        r[400] -= 0.9
        a, b = self.masks(self.left, r)
        self.assertTrue(b[400])
        self.assertFalse(b[399])
        self.assertFalse(b[401])
        self.assertFalse(a.any())

    def test_irregular_sampling_with_shared_signal_and_isolated_spike(self):
        t = self.t + 0.0003*np.sin(self.t*10)
        s = 4 + np.sin(t**2)
        left = s + 0.4 + 0.01*t
        right = s - 0.1 + 0.02*t
        a, b = self.masks(left, right, t)
        self.assertFalse(a.any())
        self.assertFalse(b.any())
        left[500] += .7
        a, b = self.masks(left, right, t)
        self.assertTrue(a[500])
        self.assertFalse(b.any())

    def test_missing_eye_prevents_unjustified_rejection(self):
        l = self.left.copy()
        l[500] += .7
        bad_right = self.zero.copy()
        bad_right[500] = True
        a, b = self.masks(l, self.right, invalid_right=bad_right)
        self.assertFalse(a[500])
        self.assertFalse(b[500])

    def test_too_few_clean_triples_skip_safely(self):
        t = np.arange(30, dtype=float)
        l = np.full(30, 4.)
        bad = np.zeros(30, dtype=bool)
        a, b = differential_innovation_masks(t, l, l, bad, bad, self.config)
        self.assertFalse(a.any())
        self.assertFalse(b.any())

    def test_rejects_bad_shapes_and_parameters(self):
        with self.assertRaises(ValueError):
            self.masks(left=self.left[:-1])
        with self.assertRaises(ValueError):
            self.masks(t=np.zeros(len(self.t)))
        with self.assertRaisesRegex(ValueError, "Binocular innovation requires both"):
            clean_eye(self.t, self.left, "mask_binocular_innovation", self.config)
        with self.assertRaises(ValueError):
            PupilConfig(binocular_peak_ratio=1)

    @patch("starting_notebooks.pupillometry.processing.pipeline.artefact_mask")
    def test_pipeline_retains_untouched_values_and_flags_only_one_eye(self, artefact_mask):
        artefact_mask.side_effect = lambda t, x, config: np.zeros(len(t), bool)
        left = self.left.copy()
        left[500] += .8
        frame = pd.DataFrame({
            "time_s": self.t,
            "pupildiameter_left": left,
            "pupildiameter_right": self.right,
        })
        result = clean_pupil(frame, "mask_binocular_innovation", self.config)
        self.assertTrue(result.loc[500, "left_flagged"])
        self.assertFalse(result.loc[500, "right_flagged"])
        self.assertTrue(np.isnan(result.loc[500, "pupildiameter_left"]))
        self.assertTrue(np.isfinite(result.loc[500, "pupildiameter_right"]))
        np.testing.assert_allclose(
            result.loc[~result.left_flagged, "pupildiameter_left"],
            frame.loc[~result.left_flagged, "pupildiameter_left"],
        )
        self.assertFalse(result.left_interpolated.any())
        self.assertFalse(result.right_interpolated.any())

    @patch("starting_notebooks.pupillometry.processing.pipeline.artefact_mask")
    def test_synthetic_probes_include_negative_controls(self, artefact_mask):
        artefact_mask.side_effect = lambda t, x, config: np.zeros(len(t), bool)
        t = np.arange(5000)/100.
        s = 4 + .1*np.sin(t)
        frame = pd.DataFrame({
            "time_s": t,
            "pupildiameter_left": s + .2,
            "pupildiameter_right": s - .3,
        })
        rec = SimpleNamespace(
            path=Path("P001_day-1_task-artefact_multimodal.bdf"),
            participant="P001", samples=frame,
        )
        result = pd.DataFrame(probe_recording(rec, self.config))
        self.assertEqual(len(result), 12)
        left = result[(result.scenario == "left_spike") &
                      (result.method == "mask_binocular_innovation")].iloc[0]
        self.assertEqual(left.newly_left_rejected, left.injection_sites)
        self.assertEqual(left.newly_right_rejected, 0)
        common = result[(result.scenario == "shared_spike") &
                        (result.method == "mask_binocular_innovation")].iloc[0]
        self.assertEqual(common.newly_either_rejected, 0)
        old_common = result[(result.scenario == "shared_spike") &
                            (result.method == "mask_curvature")].iloc[0]
        self.assertGreater(old_common.newly_both_rejected, 0)
        smooth = result[(result.scenario == "shared_smooth") &
                        (result.method == "mask_binocular_innovation")].iloc[0]
        self.assertEqual(smooth.newly_either_rejected, 0)


if __name__ == "__main__":
    unittest.main()
