"""Run the frozen eye-only comparison on participants outside the calibration pilot."""
import argparse
from pathlib import Path
import zlib
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from ..config import EYES, PupilConfig
from ..data.discovery import discover_recordings
from ..data.loader import load_pupil_recording
from ..data.metadata import MissingOculometryError
from ..processing.pipeline import clean_eye
from .budgets import compare_budgets
from .injections import injection_rows
from .review import prepare_review, review_candidates

PILOT = {"P001", "P002", "P004", "P047"}
METHODS = ("mask_only", "mask_curvature", "mask_speed_mad", "mask_size_zscore")


def evaluate(path):
    try:
        rec = load_pupil_recording(path)
    except MissingOculometryError:
        return [], [], [], [path.stem]
    config = PupilConfig()
    budgets, injections, review = [], [], []
    for eye in EYES:
        t = rec.samples.time_s.to_numpy()
        x = rec.samples[f"pupildiameter_{eye}"].to_numpy()
        rng = np.random.default_rng(zlib.crc32(f"42:{path.stem}:{eye}".encode()))
        masks = {m:clean_eye(t,x,m,config)[1] for m in METHODS}
        key = dict(participant=rec.participant, recording=path.stem, eye=eye)
        for row in compare_budgets(t,x,masks["mask_only"],config,rng):
            budgets.append(dict(**key, **row))
        for row in injection_rows(t,x,masks,config,rng):
            injections.append(dict(**key, **row))
        review.extend(review_candidates(rec,eye,masks,rng))
    return budgets, injections, review, []


def run(data_dir, out_dir, *, pilot=False, n_jobs=12):
    paths = [p for p in discover_recordings(Path(data_dir),"CURATED") if (p.parent.name in PILOT)==pilot]
    if not paths:
        raise ValueError("No recordings for the selected cohort")
    out = Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        results = Parallel(n_jobs=n_jobs)(delayed(evaluate)(p) for p in paths)
    budgets,injections,review,skips = ([r for part in group for r in part] for group in zip(*results))
    if not budgets:
        raise ValueError("No eye recordings in selected cohort")
    pd.DataFrame(budgets).to_csv(out/"budgets.csv",index=False)
    pd.DataFrame(injections).to_csv(out/"injections.csv",index=False)
    pd.Series(skips,name="missing_oculometry").to_csv(out/"skipped.csv",index=False)
    prepare_review(review,out,42)
    print(f"Evaluated {len(paths)-len(skips)} recordings; {len(skips)} missing eye streams",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--n-jobs",type=int,default=12)
    run(**vars(parser.parse_args()))
