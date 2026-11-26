"""Participant-level uncertainty for saved experiment CSVs; no BDF reprocessing."""
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from src.evaluation.uncertainty.inference import (
    ALPHA, MARGIN_PP, REPEATS,
)
from src.evaluation.uncertainty.curves import (
    curve_table, fixed_reference,
)
from src.evaluation.uncertainty.tables import (
    adaptive_tables, curvature_tables,
)
from threadpoolctl import threadpool_limits


def run(out_dir, *, curvature_dir=None, adaptive_dir=None,
        efficiency_dir=None, repeats=REPEATS, seed=42, margin_pp=MARGIN_PP):
    if repeats < 1000 or not np.isfinite(margin_pp) or margin_pp<=0:
        raise ValueError("Need at least 1000 bootstrap repeats and a positive margin")
    if not any((curvature_dir,adaptive_dir,efficiency_dir)):
        raise ValueError("Supply at least one experiment result directory")
    rng = np.random.default_rng(seed)
    levels,contrasts,tests = [],[],[]
    with threadpool_limits(limits=1):
        if curvature_dir:
            a,b = curvature_tables(curvature_dir,rng,repeats)
            levels.extend(a); contrasts.extend(b)
        if adaptive_dir:
            folder = Path(adaptive_dir)
            for name, test in (("development",False),("heldout",True)):
                path = folder/f"adaptive_{name}_participants.csv"
                if not path.exists() and name=="heldout":
                    continue
                a,b,c = adaptive_tables(path,"adaptive_"+name,rng,repeats,margin_pp,test)
                levels.extend(a); contrasts.extend(b); tests.extend(c)
        if efficiency_dir:
            p = pd.read_csv(Path(efficiency_dir)/"runtime_participant_speedups.csv")
            p["log_speedup"] = np.log(p.curvature_speedup.where(p.curvature_speedup>0))
            wide = p.pivot(index="participant",columns="method",values="log_speedup")
            for reference in ("mask_curvature","mask_curvature_quantile","mask_curvature_mad",
                              "mask_curvature5","mask_curvature5_quantile","mask_curvature5_mad"):
                if reference not in wide:
                    continue
                relative = wide.sub(wide[reference],axis=0).stack().rename("log_speedup").reset_index()
                a,b = curve_table(relative,["method"],["log_speedup"],
                                  "efficiency_reference:"+reference,
                                  rng,repeats,fixed_reference("method",reference))
                # Exponentiate log means, intervals and contrasts to speedup ratios.
                for r in a+b:
                    for field in ("estimate","percentile_low","percentile_high","bca_low","bca_high",
                                  "band_estimate","band_low","band_high"):
                        r[field] = np.exp(r[field])
                    r["metric"] = "geometric_speedup"
                levels.extend(a); contrasts.extend(b)
    out = Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(levels).to_csv(out/"uncertainty_pointwise_and_bands.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"uncertainty_paired_contrasts.csv",index=False)
    test_columns = ["family","candidate","margin_pp","paired_participants",
                    "retention_difference_pp","one_sided_lower95_pp","tost_ci90_low_pp",
                    "tost_ci90_high_pp","p_noninferiority","p_equivalence","joint_participants",
                    "joint_retention_difference_pp","joint_coverage_difference_pp",
                    "p_joint_retention","p_joint_coverage","p_joint","p_noninferiority_holm",
                    "noninferiority_reject_null","p_equivalence_holm","equivalence_reject_null",
                    "p_joint_holm","joint_reject_null"]
    pd.DataFrame(tests,columns=test_columns).to_csv(out/"retention_hypothesis_tests.csv",index=False)
    metadata = dict(bootstrap_repeats=repeats,seed=seed,alpha=ALPHA,margin_pp=margin_pp,
                    margin_status="exploratory_project_choice_not_clinically_validated",
                    unit="participant",pointwise="percentile and BCa for participant means",
                    simultaneous="complete-case max standardized bootstrap deviations per family and metric",
                    multiplicity="Holm within family and metric; NI, TOST, joint separate families",
                    tests="paired t approximations, undefined for constant contrasts",
                    retrospective_habs=True,cohort_scaling="existing empirical subsampling intervals unchanged",
                    level_rows=len(levels),contrast_rows=len(contrasts),retention_tests=len(tests),
                    inputs={k:str(v) for k,v in dict(curvature=curvature_dir,adaptive=adaptive_dir,
                            efficiency=efficiency_dir).items() if v})
    (out/"uncertainty_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir",type=Path)
    for name in ("curvature","adaptive","efficiency"):
        parser.add_argument(f"--{name}-dir",type=Path)
    parser.add_argument("--repeats",type=int,default=REPEATS)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--margin-pp",type=float,default=MARGIN_PP)
    print(run(**vars(parser.parse_args())))
