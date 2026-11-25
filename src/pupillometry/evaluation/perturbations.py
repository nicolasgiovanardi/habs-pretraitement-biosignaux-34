"""Run identical signed perturbations through each production mask on both eyes."""
import numpy as np
from ..config import BATCH_PIPELINES, EYES
from ..processing.pipeline import clean_pupil


def artifact_probes(rec, retained, config):
    frame = rec.samples
    t = frame.time_s.to_numpy()
    fs = 1 / np.median(np.diff(t))
    flank = max(1, round(.1 * fs))
    pad = round(fs / 2) + flank + 2
    good = retained["mask_only"]["left"] & retained["mask_only"]["right"]
    candidates = [c for c in range(pad, len(t)-pad, 3*pad) if good[c-pad:c+pad+1].all()]
    centres = np.array(candidates, dtype=int)
    if len(centres) > 16:
        centres = centres[np.linspace(0, len(centres)-1, 16, dtype=int)]
    rows = []
    for scenario, duration, shared in (("unilateral_spike", 0, False), ("shared_spike", 0, True),
                                       ("step_100ms", .1, False), ("step_1s", 1., False)):
        width = max(1, round(duration * fs))
        spans = centres[:, None] - width//2 + np.arange(width)
        neighbours = np.column_stack((spans[:, :1] - np.arange(1, flank+1),
                                      spans[:, -1:] + np.arange(1, flank+1)))
        # Balance polarity independently of which eye receives the disturbance.
        site = np.arange(len(centres))
        signs = np.where(site % 2, -1, 1)
        target = site // 2 % 2
        altered = frame.copy()
        for i, eye in enumerate(EYES):
            selected = (target == i) | shared
            x = frame[f"pupildiameter_{eye}"].to_numpy().copy()
            x[spans[selected]] += .6 * signs[selected, None]
            altered[f"pupildiameter_{eye}"] = x
        for method in BATCH_PIPELINES:
            output = clean_pupil(altered, method, config)
            for i, eye in enumerate(EYES):
                before = retained[method][eye]
                newly = before & ~np.isfinite(output[f"pupildiameter_{eye}"].to_numpy())
                for sign in (-1, 1):
                    for injected in ([True] if shared else [True, False]):
                        idx = (signs == sign) & (((target == i) | shared) == injected)
                        event = newly[spans[idx]]
                        rows.append(dict(participant=rec.participant, recording=rec.path.stem,
                            method=method, eye=eye, scenario=scenario, sign=sign,
                            injected_eye=injected, events=int(idx.sum()),
                            detected=int(event.any(axis=1).sum()), affected_samples=event.size,
                            affected_rejected=int(event.sum()), center_rejected=int(newly[centres[idx]].sum()),
                            retained_flank_samples=int(before[neighbours[idx]].sum()),
                            flank_rejected=int(newly[neighbours[idx]].sum())))
    return rows
