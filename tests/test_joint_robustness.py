"""Shared inputs, local score update parity, grids and paired inference."""
from dataclasses import replace
import unittest

import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.frozen_curvature import frozen_config
from starting_notebooks.pupillometry.joint_robustness import (
    policies,score,updated_score,artifact_rows,noise_rows,sampling_rows,inference,
)


class JointRobustnessTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(1201)/200.
        self.x = 4+np.random.default_rng(42).normal(0,.01,len(self.t))
        self.valid = np.ones(len(self.t),dtype=bool)
        self.valid[500:510] = False
        self.config = replace(frozen_config(),curvature5_mad_multiplier=8.)

    def test_no_implicit_five_mad(self):
        self.assertNotIn((5,"mad"),policies(frozen_config()))
        self.assertIn((5,"mad"),policies(self.config))
        self.assertIn((5,"dt_squared"),policies(self.config,scaled=True))

    def test_local_update_matches_full_recomputation(self):
        y = np.where(self.valid,self.x,np.nan)
        spans = [(200,198,205),(600,598,605),(0,0,2),(1200,1199,1201)]
        changed = y.copy()
        for _,lo,hi in spans:
            changed[lo:hi] += .6
        for points in (3,5):
            expected = score(self.t,changed,points)
            actual = updated_score(self.t,changed,score(self.t,y,points),spans,points)
            np.testing.assert_allclose(actual,expected,atol=1e-12,equal_nan=True)

    def test_full_morphology_grid_and_shared_sites(self):
        table = pd.DataFrame(artifact_rows(self.t,self.x,self.valid,self.config))
        self.assertEqual(len(table),256*6)
        self.assertTrue(table.groupby(["shape","amplitude_mm","duration_s","sign"]).events.nunique().eq(1).all())
        self.assertTrue(table.detected.le(table.events).all())
        self.assertTrue(table.neighbor_new.le(table.neighbor_initial).all())
        self.assertTrue(table.affected_new.le(table.affected_initial).all())

    def test_noise_and_missingness_shared_realizations(self):
        table = pd.DataFrame(noise_rows(self.t,self.x,self.valid,self.config,
                                      np.random.default_rng(3),1))
        self.assertEqual(len(table),15*6)
        groups = table.groupby(["perturbation","level","replicate"])
        self.assertTrue(groups.available.nunique().eq(1).all())
        self.assertTrue(groups.missing.nunique().eq(1).all())
        self.assertTrue(table.rejected.le(table.eligible).all())
        self.assertTrue((table.retained+table.rejected).eq(table.available).all())
        zero = table[table.level.eq(0)]
        self.assertTrue(zero.missing.eq(0).all())
        self.assertTrue(zero.groupby(["points","policy"]).rejected.nunique().eq(1).all())

    def test_sampling_and_paired_inference(self):
        table = pd.DataFrame(sampling_rows(self.t,self.x,self.valid,self.config))
        self.assertEqual(len(table),5*8)
        self.assertTrue(table.groupby("target_rate_hz").events.nunique().eq(1).all())
        self.assertTrue(table.groupby("target_rate_hz").available.nunique().eq(1).all())
        self.assertTrue(table.pulse_new.le(table.pulse_initial).all())
        self.assertTrue(table.detected.le(table.events).all())
        p = pd.concat([table.assign(participant=f"P{i}") for i in range(3)],ignore_index=True)
        people,levels,contrasts = inference(p,"sampling_rate",np.random.default_rng(2),1000)
        self.assertEqual(len(people),3*5*8)
        self.assertEqual(len(contrasts),5*4*8)
        self.assertTrue(all(r["participants"]==3 for r in levels if np.isfinite(r["estimate"])))


if __name__=="__main__":
    unittest.main()
