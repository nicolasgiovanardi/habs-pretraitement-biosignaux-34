"""Equal-retention evaluation with explicit support for eye-attributed BDI scores."""
import zlib
import numpy as np
import pandas as pd
from ..config import EYES
from ..processing.binocular import innovation_scores
from .budgets import compare_budgets


def matched_peaks(rec, retained, config):
    t = rec.samples.time_s.to_numpy()
    eyes = [rec.samples[f"pupildiameter_{eye}"].to_numpy() for eye in EYES]
    masks = [~retained["mask_only"][eye] for eye in EYES]
    scores = innovation_scores(t, *eyes, *masks, config)
    rows = []
    for eye, x, base, score in zip(EYES, eyes, masks, scores):
        rng = np.random.default_rng(zlib.crc32(f"42:{rec.path.stem}:{eye}".encode()))
        for row in compare_budgets(t, x, base, config, rng, bdi_score=score):
            rows.append(dict(participant=rec.participant, recording=rec.path.stem, eye=eye, **row))
    return rows


def report_budgets(frame, folder):
    frame.to_csv(folder / "bdi_budgets.csv", index=False)
    frame = frame.reindex(columns=frame.columns.union(["covered_jump_episodes", "raw_jump_episodes"], sort=False))
    values = frame.loc[frame.feasible].groupby(["participant", "scope", "target", "method"])[
        ["raw_jump_episodes", "covered_jump_episodes"]].sum()
    values["coverage_pct"] = 100 * values.covered_jump_episodes / values.raw_jump_episodes.replace(0, np.nan)
    values.to_csv(folder / "bdi_budget_participants.csv")
    result = frame.groupby(["scope", "target", "method"]).agg(
        total_eyes=("feasible", "size"), feasible_eyes=("feasible", "sum"))
    stats = values.groupby(["scope", "target", "method"]).coverage_pct.agg(["mean", "count"])
    result.join(stats.rename(columns={"mean": "participant_mean_coverage_pct",
                                      "count": "eligible_participants"})).to_csv(folder / "bdi_budget_summary.csv")
