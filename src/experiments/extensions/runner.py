"""Run the six-priority research extension without changing production CLEAR."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess

import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
from src.experiments.ablation.common import _participant_seed
from src.experiments.calibration.runner import calibration_split
from src.pupillometry.config import PupilConfig
from .cohort import recording_rows
from .metrics import QUANTILES, TARGETS
from .scores import KRET_SCALES
from .summary import write_cohort
from .theory import phase_diagram, prevalence_trials


def run(data_dir,out_dir,*,seed=42,n_jobs=4,include_pilot=False,max_recordings=None,
        repeats=4000,trials=64,phase_trials=256,git_revision=None):
    data,out = Path(data_dir).resolve(),Path(out_dir).resolve()
    if data==out or data in out.parents or n_jobs<1 or repeats<1000 or trials<2 or phase_trials<2:
        raise ValueError("Separate output directory; positive workers, >=1000 resamples and >=2 trials")
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        phase_diagram(seed,phase_trials).to_csv(out/"phase_diagram.csv",index=False)
        prevalence = prevalence_trials(seed,trials)
        prevalence.to_csv(out/"prevalence_trials.csv",index=False)
        keys = ["pattern","prevalence","amplitude_mm","points","quantile"]
        metrics = ["precision_pct","recall_pct","f1_pct","false_positive_pct","rejected_pct",
                   "recall_ceiling_pct","strict_separation"]
        groups = prevalence.groupby(keys)[metrics]
        groups.mean().join(groups.count().add_suffix("_n")).reset_index().to_csv(
            out/"prevalence_summary.csv",index=False)
    paths,skipped,people,dev,held = calibration_split(data,include_pilot,max_recordings,seed)
    selected = [p for p in paths if p.parent.name in held]
    if not selected:
        raise ValueError("At least two usable participants required for a retrospective split")
    pd.DataFrame(skipped,columns=["recording","reason"]).to_csv(out/"skipped.csv",index=False)
    pd.DataFrame(dict(participant=people,split=["heldout" if p in held else "development" for p in people])
                 ).to_csv(out/"split.csv",index=False)
    print(f"Extension: {len(selected)} held-out recordings, {len(held)} participants, {n_jobs} workers",flush=True)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        blocks = Parallel(n_jobs=n_jobs,verbose=10)(
            delayed(recording_rows)(p,_participant_seed(seed,p.stem)) for p in selected)
    with threadpool_limits(limits=1):
        for i,kind in enumerate(("matched","quantile","controls")):
            frame = pd.DataFrame(r for block in blocks for r in block[i])
            write_cohort(frame,out,kind,seed,repeats)
    try:
        revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git","status","--porcelain"],text=True))
    except (OSError,subprocess.CalledProcessError):
        revision,dirty = None,None
    meta = dict(seed=seed,git_revision=git_revision or revision,
                source_git_dirty=False if git_revision else dirty,config=asdict(PupilConfig()),retrospective=True,
                excluded_pilot=not include_pilot,development_participants=len(dev),heldout_participants=len(held),
                recordings=len(selected),scanned_recordings=len(paths),skipped=len(skipped),
                bootstrap_repeats=repeats,prevalence_trials=trials,phase_trials=phase_trials,
                quantiles=list(QUANTILES),retention_targets=list(TARGETS),kret_scales=list(KRET_SCALES),
                scope="pairwise and all-ranker common support plus corrected four-stencil common support; raw/mask-only native controls",
                synthetic="prevalence and phase isolate Stage 2; cohort probes rerun Stage 1",
                limitations="ranked adaptations; common-support feasibility varies; retrospective HABS; no natural labels")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta),flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir",type=Path)
    parser.add_argument("out_dir",type=Path)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--n-jobs",type=int,default=4)
    parser.add_argument("--include-pilot",action="store_true")
    parser.add_argument("--max-recordings",type=int)
    parser.add_argument("--repeats",type=int,default=4000)
    parser.add_argument("--trials",type=int,default=64)
    parser.add_argument("--phase-trials",type=int,default=256)
    run(**vars(parser.parse_args()))
