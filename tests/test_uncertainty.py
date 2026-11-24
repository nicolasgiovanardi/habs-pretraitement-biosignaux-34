"""Checks for participant-level inference and explicit multiplicity."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import t

from starting_notebooks.pupillometry.uncertainty import (
    holm, point_interval, simultaneous_band, mean_test, ratio_people,
    curve_table, fixed_reference, retention_tests, run,
)


class UncertaintyTests(unittest.TestCase):
    def test_holm_monotonicity_and_undefined_family_member(self):
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])
        np.testing.assert_allclose(holm([.01,np.nan,.04]),[.03,np.nan,.08],
                                   equal_nan=True)

    def test_bca_and_percentile_for_mean(self):
        x = np.arange(1.,41.)
        row = point_interval(x,np.random.default_rng(42),4000)
        self.assertEqual(row["participants"],40)
        self.assertAlmostEqual(row["estimate"],20.5)
        self.assertLess(row["bca_low"],20.5)
        self.assertGreater(row["bca_high"],20.5)
        self.assertEqual(row["interval_status"],"ok")
        constant = point_interval([1,1,1],np.random.default_rng(42))
        self.assertEqual(constant["interval_status"],"constant_empirical_sample")
        self.assertTrue(np.isnan(constant["bca_low"]))
        self.assertTrue(np.isnan(point_interval([1],np.random.default_rng(42))["percentile_low"]))

    def test_simultaneous_band_complete_participants(self):
        wide = pd.DataFrame({"a":[1.,2,3,4,np.nan],"b":[2.,4,6,8,10]})
        band = simultaneous_band(wide,np.random.default_rng(42),1000)
        self.assertEqual(band["a"]["band_participants"],4)
        self.assertAlmostEqual(band["b"]["band_estimate"],5)
        self.assertAlmostEqual(band["b"]["band_high"]-5,2*(band["a"]["band_high"]-2.5))
        no_common = simultaneous_band(pd.DataFrame({"a":[1,np.nan],"b":[np.nan,2]}),
                                      np.random.default_rng(42))
        self.assertTrue(np.isnan(no_common["a"]["band_low"]))

    def test_pool_counts_before_participant_mean(self):
        frame = pd.DataFrame(dict(participant=["a","a","b","c"],
                                  condition=[1]*4, hits=[1,0,1,np.nan],
                                  total=[1,9,1,4]))
        out = ratio_people(frame,["condition"],{"pct":("hits","total",100)})
        result = out.set_index("participant").pct
        self.assertAlmostEqual(result["a"],10)
        self.assertAlmostEqual(result["b"],100)
        self.assertTrue(np.isnan(result["c"]))

    def test_paired_contrast_and_holm(self):
        people = pd.DataFrame([dict(participant=f"p{i}",condition=c,value=i+c*(1+i/20))
                               for i in range(30) for c in (0,1,2)])
        levels, differences = curve_table(people,["condition"],["value"],"test",
                                 np.random.default_rng(42),1000,fixed_reference("condition",0))
        self.assertEqual(len(levels),3)
        self.assertEqual(len(differences),2)
        self.assertTrue(all(r["participants"]==30 and r["p_holm"]<.05 for r in differences))
        self.assertTrue(all(r["p_holm"]>=r["p_raw"] for r in differences))

    def test_noninferiority_equivalence_and_joint(self):
        d = np.linspace(-.2,.2,100)+.3
        people = pd.DataFrame([dict(participant=f"p{i}",candidate=c,
                         retention_pct=97+(d[i] if c=="better" else (-1+d[i] if c=="worse" else 0)),
                         jump_coverage_pct=30+(5+d[i] if c!="fixed" else 0))
                         for i in range(100) for c in ("fixed","better","worse")])
        table = pd.DataFrame(retention_tests(people,"test")).set_index("candidate")
        self.assertTrue(table.loc["better","noninferiority_reject_null"])
        self.assertTrue(table.loc["better","equivalence_reject_null"])
        self.assertTrue(table.loc["better","joint_reject_null"])
        self.assertFalse(table.loc["worse","noninferiority_reject_null"])
        self.assertFalse(table.loc["worse","joint_reject_null"])
        expected = t.sf((d.mean()+.5)/(d.std(ddof=1)/10),99)
        self.assertAlmostEqual(mean_test(d,-.5,"greater")["p"],expected)
        self.assertTrue(np.isnan(mean_test([0.,0.,0.])["p"]))

    def test_saved_adaptive_data_workflow(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            rows = [dict(participant=f"p{i}",candidate=c,
                         retention_pct=97+(i/100 if c=="adaptive" else 0),
                         jump_coverage_pct=30+(i/10 if c=="adaptive" else 0))
                    for i in range(20) for c in ("fixed","adaptive")]
            for split in ("development","heldout"):
                pd.DataFrame(rows).to_csv(folder/f"adaptive_{split}_participants.csv",index=False)
            meta = run(folder/"stats",adaptive_dir=folder,repeats=1000)
            self.assertEqual(meta["retention_tests"],1)
            result = pd.read_csv(folder/"stats"/"uncertainty_paired_contrasts.csv")
            self.assertTrue(result.loc[result.family.eq("adaptive_development"),"p_holm"].isna().all())
            self.assertTrue(result.loc[result.family.eq("adaptive_heldout"),"p_holm"].notna().all())


if __name__ == "__main__":
    unittest.main()
