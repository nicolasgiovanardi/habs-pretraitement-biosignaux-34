"""Eligibility and counting invariants for the expanded experiment."""
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from starting_notebooks.pupillometry.config import BATCH_PIPELINES, EYES, PupilConfig
from starting_notebooks.pupillometry.evaluation.perturbations import artifact_probes
from starting_notebooks.pupillometry.validation.bdi_budgets import matched_peaks


class StudyTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(1200) / 100
        x = np.full(len(t), 4.)
        self.rec = SimpleNamespace(samples=pd.DataFrame({
            "time_s": t, "pupildiameter_left": x, "pupildiameter_right": x}),
            path=Path("demo.bdf"), participant="P001")
        self.retained = {m: {e: np.ones(len(t), bool) for e in EYES} for m in BATCH_PIPELINES}

    def test_bdi_never_ranks_unattributable_samples(self):
        rows = pd.DataFrame(matched_peaks(self.rec, self.retained, PupilConfig()))
        self.assertEqual(set(rows.scope), {"attributed_peaks", "binocular_all_valid"})
        self.assertEqual(set(rows.method), {"bdi", "size", "speed", "curvature", "moving_average"})
        self.assertEqual(rows.loc[rows.method.eq("bdi"), "rankable_count"].max(), 0)
        self.assertFalse(rows.feasible.any())

    def test_all_methods_receive_identical_injections(self):
        probes = pd.DataFrame(artifact_probes(self.rec, self.retained, PupilConfig()))
        self.assertEqual(set(probes.method), set(BATCH_PIPELINES))
        self.assertTrue(probes.groupby(["scenario", "sign", "eye", "injected_eye"]).events.nunique().eq(1).all())
        self.assertEqual(probes.loc[probes.method.eq("raw"), "affected_rejected"].sum(), 0)
        self.assertTrue(probes.affected_rejected.le(probes.affected_samples).all())
        self.assertTrue(probes.flank_rejected.le(probes.retained_flank_samples).all())
