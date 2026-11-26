"""Regression checks for the extended theoretical and empirical protocol."""
from dataclasses import replace
import unittest
import numpy as np
import pandas as pd

from src.experiments.extensions.theory import (
    localization_bound,phase_diagram,prevalence_truth,prevalence_trials,
)
from src.experiments.extensions.scores import rank_indices,matched_mask,scores_for_pair
from src.experiments.extensions.metrics import ranked_rows,quantile_rows,control_rows
from src.pupillometry.clear import clean_pupil
from src.pupillometry.config import PupilConfig


class ExtensionTests(unittest.TestCase):
    def test_lower_envelope(self):
        for ratio,k in ((0.,9),(.1,7),(.5,5),(3.,3)):
            self.assertEqual(min((3,5,7,9),key=lambda p:localization_bound(p,ratio,1)),k)
        for ratio,p,q in ((1/13,7,9),(4/17,5,7),(2.,3,5)):
            self.assertAlmostEqual(localization_bound(p,ratio,1),localization_bound(q,ratio,1))

    def test_certified_phase(self):
        rows=phase_diagram(trials=16)
        self.assertEqual(len(rows),720)
        self.assertTrue(rows.loc[rows.certified,"midpoint_success_pct"].eq(100).all())

    def test_prevalence_exact_budget_and_separation(self):
        rng=np.random.default_rng(42)
        for pattern in ("isolated","clustered"):
            truth=prevalence_truth(2004,.2,pattern,rng)
            self.assertEqual(truth.sum(),400)
            if pattern=="isolated":
                self.assertGreaterEqual(np.diff(np.flatnonzero(truth)).min(),5)
        rows=prevalence_trials(trials=2)
        self.assertTrue((rows.tp<=np.minimum(rows.positives,rows.rejected)).all())
        self.assertTrue((rows.tp+rows.fp==rows.rejected).all())
        self.assertTrue((rows.tp+rows.fn==rows.positives).all())
        strict=rows[rows.strict_separation]
        self.assertTrue((strict.tp==np.minimum(strict.positives,strict.rejected)).all())

    def test_exact_matching_and_ties(self):
        score=np.array([1.,3.,3.,2.,np.nan,0.])
        rank=rank_indices(score,np.isfinite(score),np.array([2,1,0,3,4,5]))
        self.assertEqual(rank.tolist(),[2,1,3,0,5])
        mask=matched_mask(np.zeros(6,bool),np.ones(6,bool),rank,50)
        self.assertEqual(np.flatnonzero(mask).tolist(),[1,2,3])
        self.assertIsNone(matched_mask(np.ones(6,bool),np.ones(6,bool),rank,50))

    def test_real_protocol_in_memory(self):
        rng=np.random.default_rng(1)
        t=np.arange(1200)/200
        eyes=[4+.1*np.sin(t)+rng.normal(0,.05,len(t)) for _ in range(2)]
        cfg=PupilConfig()
        raw=scores_for_pair(t,eyes,cfg)
        spike=[x.copy() for x in eyes]
        sites=np.array([300,700])
        spike[0][sites]+=.5
        pulse_ids=np.arange(450,550)
        pulse=[x.copy() for x in eyes]
        for x in pulse:x[pulse_ids]+=.25*np.hanning(len(pulse_ids))
        altered=[scores_for_pair(t,x,cfg) for x in (spike,pulse)]
        states=[raw[0],altered[0][0],altered[1][0]]
        signals=[eyes[0],spike[0],pulse[0]]
        rows=pd.DataFrame(ranked_rows(t,signals,states,sites,pulse_ids,cfg,rng))
        self.assertEqual(len(rows),78)
        feasible=rows[rows.feasible]
        self.assertTrue(len(feasible)>0)
        self.assertTrue((feasible.retained==np.round(feasible.observed*feasible.target/100)).all())
        self.assertTrue(feasible.groupby(["panel","comparison","target"]).retained.nunique().eq(1).all())
        frame=pd.DataFrame({"time_s":t,"pupildiameter_left":eyes[0],"pupildiameter_right":eyes[1]})
        quant=pd.DataFrame(quantile_rows(t,signals,states,sites,pulse_ids,cfg))
        for _,row in quant.iterrows():
            method="mask_curvature5_quantile" if row.method=="curvature5" else "mask_curvature_quantile"
            cleaned=clean_pupil(frame,method,replace(cfg,curvature_quantile=row["quantile"]))
            self.assertEqual(row.retained,cleaned.pupildiameter_left.notna().sum())
        controls=pd.DataFrame(control_rows(t,signals,states,sites,pulse_ids,cfg))
        self.assertEqual(controls.loc[controls.method=="raw","retained"].iloc[0],len(t))
