"""Adaptive curvature invariants and calibration accounting."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.config import BATCH_PIPELINES, PupilConfig
from starting_notebooks.pupillometry.processing.pipeline import clean_eye
from starting_notebooks.pupillometry.processing.robust import adaptive_curvature_threshold, curvature_error
from starting_notebooks.pupillometry.adaptive_experiments import (
    FIXED, MAD, QUANTILE, choose_multiplier, evaluate_eye, summarize,
    paired_differences,
)


class AdaptiveTests(unittest.TestCase):
    def test_mad_rule_is_scale_equivariant_and_ignores_nan(self):
        cfg = replace(PupilConfig(), curvature_min_scores=3, curvature_mad_multiplier=4)
        values = np.array([.01, .02, .03, .04, .05, np.nan])
        threshold, status = adaptive_curvature_threshold(values, MAD, cfg)
        self.assertEqual(status, "adaptive")
        self.assertAlmostEqual(threshold, .07)
        scaled, _ = adaptive_curvature_threshold(3*values, MAD, cfg)
        self.assertAlmostEqual(scaled, 3*threshold)

    def test_quantile_and_fallbacks(self):
        cfg = replace(PupilConfig(), curvature_min_scores=3)
        values = np.array([.1, .2, .3, .4, np.nan])
        self.assertAlmostEqual(adaptive_curvature_threshold(values, QUANTILE, cfg)[0],
                               np.quantile(values[:4], .977))
        self.assertEqual(adaptive_curvature_threshold([.1, np.nan], MAD, cfg),
                         (.293, "insufficient_scores"))
        self.assertEqual(adaptive_curvature_threshold(np.ones(5), MAD, cfg),
                         (.293, "degenerate_mad"))
        self.assertEqual(adaptive_curvature_threshold(np.zeros(5), QUANTILE, cfg),
                         (.293, "degenerate_cutoff"))

    @patch("starting_notebooks.pupillometry.processing.pipeline.artefact_mask")
    def test_pipeline_uses_recording_specific_threshold_without_imputation(self, mask):
        mask.side_effect = lambda t,x,cfg: ~np.isfinite(x)
        cfg = PupilConfig()
        t = np.arange(1000)/100.
        x = 4 + np.random.default_rng(4).normal(0,.02,len(t))
        x[500] += .7
        x[30] = np.nan
        for method in (MAD, QUANTILE):
            cutoff, _ = adaptive_curvature_threshold(curvature_error(t,x), method,cfg)
            expected = ~np.isfinite(x) | (curvature_error(t,x)>cutoff)
            y, flagged, filled = clean_eye(t,x,method,cfg)
            np.testing.assert_array_equal(flagged,expected)
            np.testing.assert_array_equal(y[~flagged],x[~flagged])
            self.assertTrue(flagged[500])
            self.assertFalse(filled.any())
        self.assertEqual(len(BATCH_PIPELINES),9)
        self.assertNotIn(MAD,BATCH_PIPELINES)

    def test_calibration_enforces_constraints_and_can_fail(self):
        frame = pd.DataFrame(dict(candidate=["fixed","mad_2","mad_4","mad_6"],
                                  retention_pct=[98,96,98,98],
                                  pulse_rejection_pct=[0,0,0.2,0.05],
                                  spike_detection_pct=[60,100,95,90],
                                  jump_coverage_pct=[20,70,60,50]))
        selected, table = choose_multiplier(frame)
        self.assertEqual(selected,6)
        self.assertEqual(table.feasible.tolist(),[False,False,True])
        selected, _ = choose_multiplier(frame,min_retention=99)
        self.assertIsNone(selected)

    @patch("starting_notebooks.pupillometry.adaptive_experiments.artefact_mask")
    def test_probe_counts_and_participant_summary(self, mask):
        mask.side_effect = lambda t,x,cfg: ~np.isfinite(x)
        cfg = PupilConfig()
        t = np.arange(3001)/100.
        x = 4 + np.random.default_rng(8).normal(0,.01,len(t))
        candidates = [("fixed",FIXED,None),("quantile",QUANTILE,None),("mad_6",MAD,6.)]
        rows = evaluate_eye(t,x,cfg,candidates)
        self.assertEqual(len(rows),3)
        self.assertGreater(rows[0]["spike_events"],0)
        self.assertEqual(len({r["spike_events"] for r in rows}),1)
        self.assertEqual(len({r["pulse_samples"] for r in rows}),1)
        for row in rows:
            self.assertLessEqual(row["spike_new_centers"],row["spike_initially_retained"])
            self.assertLessEqual(row["pulse_new_rejections"],row["pulse_initially_retained"])
        frame = pd.DataFrame([dict(participant=p,**r) for p in ("P1","P2") for r in rows])
        summary, people = summarize(frame)
        self.assertEqual(len(summary),3)
        self.assertTrue(summary.participants.eq(2).all())
        differences = pd.DataFrame(paired_differences(people,repeats=20))
        self.assertEqual(len(differences),12)
        self.assertTrue(differences.paired_participants.eq(2).all())


if __name__ == "__main__":
    unittest.main()
