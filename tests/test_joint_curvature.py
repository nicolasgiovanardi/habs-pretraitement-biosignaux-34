"""Five-point score, shared probes, independent calibration and production parity."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.config import PupilConfig, BATCH_PIPELINES
from starting_notebooks.pupillometry.frozen_curvature import frozen_config
from starting_notebooks.pupillometry.processing.robust import (
    five_point_curvature_error, adaptive_curvature_threshold,
)
from starting_notebooks.pupillometry.processing.pipeline import clean_eye
from starting_notebooks.pupillometry.adaptive_experiments import evaluate_eye, MAD5, FIXED5, QUANTILE5
from starting_notebooks.pupillometry.joint_curvature import (
    COMMON, calibration_candidates, select_five, summarize_joint, joint_inference,
)


class FivePointTests(unittest.TestCase):
    def test_affine_irregular_and_gap_eligibility(self):
        t = np.cumsum(np.linspace(.004,.008,25))
        x = 4+2*t
        c = five_point_curvature_error(t,x)
        np.testing.assert_allclose(c[2:-2],0,atol=1e-12)
        self.assertTrue(np.isnan(c[:2]).all() and np.isnan(c[-2:]).all())
        x[12] = np.nan
        self.assertTrue(np.isnan(five_point_curvature_error(t,x)[10:15]).all())
        self.assertTrue(np.isnan(five_point_curvature_error(t[:3],x[:3])).all())

    def test_impulse_and_quadratic(self):
        t = np.arange(21)*.005
        x = np.full(21,4.)
        x[10] += 1.
        c = five_point_curvature_error(t,x)
        np.testing.assert_allclose(c[8:13],[.25,.25,1.,.25,.25],atol=1e-12)
        c = five_point_curvature_error(t,4+2*t**2)
        np.testing.assert_allclose(c[2:-2],5*.005**2,atol=1e-12)

    def test_five_mad_has_no_implicit_multiplier(self):
        cfg = frozen_config()
        with self.assertRaises(ValueError):
            adaptive_curvature_threshold(np.arange(50)/100,MAD5,cfg)
        cfg = replace(cfg,curvature5_mad_multiplier=4)
        values = np.arange(50)/100
        m = np.median(values)
        self.assertAlmostEqual(adaptive_curvature_threshold(values,MAD5,cfg)[0],
                               m+4*np.median(np.abs(values-m)))

    @patch("starting_notebooks.pupillometry.processing.pipeline.artefact_mask")
    @patch("starting_notebooks.pupillometry.adaptive_experiments.artefact_mask")
    def test_same_probes_and_production_masks(self,mask1,mask2):
        mask1.side_effect = mask2.side_effect = lambda t,x,c: ~np.isfinite(x)
        t = np.arange(3001)/100.
        x = 4+np.random.default_rng(8).normal(0,.02,len(t))
        x[100] = np.nan
        cfg = replace(frozen_config(),curvature5_mad_multiplier=7.)
        candidates = [*COMMON,("mad5",MAD5,7.)]
        rows = evaluate_eye(t,x,cfg,candidates)
        self.assertEqual(len({r["spike_events"] for r in rows}),1)
        self.assertGreater(rows[0]["spike_events"],0)
        self.assertEqual(len({r["pulse_samples"] for r in rows}),1)
        self.assertEqual(len({r["spike_neighbor_samples"] for r in rows}),1)
        for row in rows:
            y,flags,filled = clean_eye(t,x,row["method"],cfg)
            self.assertEqual(np.isfinite(y).sum(),row["retained_samples"])
            self.assertFalse(filled.any())
            self.assertLessEqual(row["spike_neighbors_new_rejections"],
                                 row["spike_neighbors_initially_retained"])
        self.assertNotIn(FIXED5,BATCH_PIPELINES)
        self.assertEqual(len(calibration_candidates()),14)

    def test_independent_calibration(self):
        table = pd.DataFrame(dict(candidate=["mad3","mad5_4","mad5_8","mad5_12"],
                         retention_pct=[99,96,97.1,98],pulse_rejection_pct=[0,0,.02,.01],
                         spike_detection_pct=[100,100,95,90],jump_coverage_pct=[10,50,40,30]))
        selected,cal = select_five(table)
        self.assertEqual(selected,8.)
        self.assertEqual(len(cal),3)
        self.assertIsNone(select_five(table,min_retention=99.)[0])

    @patch("starting_notebooks.pupillometry.adaptive_experiments.artefact_mask")
    def test_joint_summary_and_contrasts(self,mask):
        mask.side_effect = lambda t,x,c: ~np.isfinite(x)
        t = np.arange(3001)/100.
        rows = []
        for i in range(3):
            x = 4+np.random.default_rng(i).normal(0,.02,len(t))
            rows.extend(dict(participant=f"P{i}",**r) for r in
                        evaluate_eye(t,x,frozen_config(),[*COMMON,("mad5",MAD5,8.)]))
        summary,people = summarize_joint(pd.DataFrame(rows))
        self.assertEqual(len(summary),6)
        levels,contrasts,tests = joint_inference(people,repeats=1000)
        self.assertEqual(len(tests),3)
        self.assertEqual({r["reference"] for r in tests},{"fixed","quantile","mad3"})
        self.assertTrue(all(" vs " in r["contrast"] for r in contrasts))


if __name__ == "__main__":
    unittest.main()
