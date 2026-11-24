"""Frozen external protocol: integrity and provenance checks, not real validation."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.external_validation import (
    CANDIDATES, load_locked_recording, read_manifest, run,
)
from starting_notebooks.pupillometry.frozen_curvature import PROTOCOL_ID, frozen_config


class ExternalProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root/"input"
        self.data.mkdir()
        self.path = self.data/"manifest.json"
        self.manifest = dict(protocol_id=PROTOCOL_ID, cohort_id="synthetic_test_only",
                             provenance="unit test generated signal",
                             participant_independence_basis="unit test, not real subjects",
                             sampling_time_source="generated 100 Hz",
                             diameter_measurement_source="synthetic",
                             independent_of_habs=True, previously_used_for_method_development=False,
                             time_unit="s", diameter_unit="mm", recordings=[])
        for j in range(2):
            t = np.arange(2001)/100.
            x = 4 + np.random.default_rng(j).normal(0,.02,len(t))
            source = self.data/f"r{j}.csv"
            pd.DataFrame(dict(time_s=t,pupildiameter_left=x,pupildiameter_right=x)).to_csv(source,index=False)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            self.manifest["recordings"].append(dict(participant=f"T{j}",recording=f"r{j}",
                                                    path=source.name,sha256=digest))
        self.write_manifest()

    def write_manifest(self):
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_frozen_parameters_and_integrity(self):
        cfg = frozen_config()
        self.assertEqual((cfg.curvature_cutoff_mm,cfg.curvature_quantile,
                          cfg.curvature_mad_multiplier,cfg.curvature_min_scores),(.293,.977,8.,40))
        _, _, records = read_manifest(self.path)
        self.assertEqual(len(records),2)
        self.assertEqual(len(load_locked_recording(records[0][2],records[0][3])[0]),2001)
        records[0][2].write_text("modified")
        with self.assertRaises(ValueError):
            load_locked_recording(records[0][2],records[0][3])

    def test_rejects_prior_use_duplicate_hash_and_one_person(self):
        self.manifest["previously_used_for_method_development"] = True
        self.write_manifest()
        with self.assertRaises(ValueError):
            read_manifest(self.path)
        self.manifest["previously_used_for_method_development"] = False
        self.manifest["recordings"][1]["participant"] = "T0"
        self.write_manifest()
        with self.assertRaises(ValueError):
            read_manifest(self.path)
        self.manifest["recordings"][1]["participant"] = "T1"
        self.manifest["recordings"][1]["sha256"] = self.manifest["recordings"][0]["sha256"]
        self.write_manifest()
        with self.assertRaises(ValueError):
            read_manifest(self.path)

    @patch("starting_notebooks.pupillometry.adaptive_experiments.artefact_mask")
    def test_external_smoke_and_no_overwrite(self, mask):
        mask.side_effect = lambda t,x,cfg: ~np.isfinite(x)
        out = self.root/"results"
        meta = run(self.path,out,n_jobs=1)
        self.assertFalse(meta["calibration_on_external_data"])
        self.assertEqual(meta["participants"],2)
        result = pd.read_csv(out/"external_summary.csv")
        self.assertEqual(set(result.candidate),{c[0] for c in CANDIDATES})
        self.assertTrue((out/"external_paired_differences.csv").exists())
        with self.assertRaises(ValueError):
            run(self.path,out,n_jobs=1)


if __name__ == "__main__":
    unittest.main()
