"""Known perturbations on separated, jointly accepted eye-only windows."""
import numpy as np
from ..processing.pipeline import clean_eye


def injection_rows(t, x, original_masks, config, rng):
    dt = np.median(np.diff(t))
    radius = max(3, round(0.5 / dt))
    margin = max(1, round(0.1 / dt))
    pad = radius + margin
    good = ~np.logical_or.reduce(list(original_masks.values()))
    # One random window per non-overlapping block; all methods see identical sites.
    centres = np.arange(pad, len(x) - 2*pad, 4*pad)
    centres += rng.integers(0, pad, size=len(centres))
    centres = [c for c in centres if good[c-pad:c+pad+1].all()]
    rng.shuffle(centres)
    centres = centres[:24]
    rows = []
    for kind in ("spike", "step", "dilation"):
        altered = x.copy()
        spans = []
        for i, c in enumerate(centres):
            amplitude = (0.5, 1.0)[i % 2]
            if kind == "dilation":
                lo, hi = c-radius, c+radius+1
                altered[lo:hi] += amplitude * np.hanning(2*radius+1)
            else:
                width = 1 if kind == "spike" else max(3, round(0.1 / dt))
                lo, hi = c-width//2, c-width//2+width
                altered[lo:hi] += (-1 if (i//2)%2 else 1) * amplitude
            spans.append((lo, hi, c))
        for method in original_masks:
            _, removed, _ = clean_eye(t, altered, method, config)
            rows.append(dict(method=method, kind=kind, events=len(spans),
                detected=sum(removed[l:h].any() for l,h,c in spans),
                centre_lost=sum(removed[c] for l,h,c in spans),
                affected_samples=sum(h-l for l,h,c in spans),
                affected_rejected=sum(removed[l:h].sum() for l,h,c in spans),
                neighbour_samples=2*margin*len(spans),
                neighbour_lost=sum(removed[l-margin:l].sum()+removed[h:h+margin].sum()
                                   for l,h,c in spans)))
    return rows
