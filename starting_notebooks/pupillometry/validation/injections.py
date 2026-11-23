"""Controlled perturbations in clean and challenging, previously observed contexts."""
import numpy as np
from ..processing.pipeline import clean_eye


def injection_rows(t, x, original_masks, config, rng):
    dt = float(np.median(np.diff(t)))
    radius = max(3, round(0.5 / dt))
    margin = max(1, round(0.1 / dt))
    pad = radius + margin
    jointly_accepted = ~np.logical_or.reduce(list(original_masks.values()))
    candidates = np.arange(pad, len(x) - 2 * pad, 4 * pad)
    candidates += rng.integers(0, pad, size=len(candidates))

    groups = {"clean": [], "challenging": []}
    for c in candidates:
        # The injected region itself must be valid and initially accepted.
        if not jointly_accepted[c-radius:c+radius+1].all():
            continue
        context = jointly_accepted[c-pad:c+pad+1]
        if context.all():
            groups["clean"].append(int(c))
        elif np.isfinite(x[c-pad:c+pad+1]).all():
            groups["challenging"].append(int(c))
    # Bound computational cost; the same sites are used across perturbations.
    for label, cap in (("clean", 16), ("challenging", 8)):
        rng.shuffle(groups[label])
        groups[label] = groups[label][:cap]

    rows = []
    for context, centres in groups.items():
        if not centres:
            continue
        for kind in ("spike", "step", "step_long", "dilation"):
            altered = x.copy()
            spans = []
            for i, c in enumerate(centres):
                amplitude = (0.5, 1.0)[i % 2]
                if kind == "dilation":
                    lo, hi = c-radius, c+radius+1
                    altered[lo:hi] += amplitude * np.hanning(2*radius+1)
                else:
                    width = (1 if kind == "spike" else
                             max(3, round((1.0 if kind == "step_long" else 0.1) / dt)))
                    lo, hi = c-width//2, c-width//2+width
                    altered[lo:hi] += (-1 if (i//2)%2 else 1) * amplitude
                spans.append((lo, hi, c))
            for method, before in original_masks.items():
                _, removed, _ = clean_eye(t, altered, method, config)
                newly_removed = removed & ~before
                rows.append(dict(
                    context=context, method=method, kind=kind, events=len(spans),
                    detected=sum(removed[l:h].any() for l, h, c in spans),
                    newly_detected=sum(newly_removed[l:h].any() for l, h, c in spans),
                    centre_lost=sum(removed[c] for l, h, c in spans),
                    newly_centre_lost=sum(newly_removed[c] for l, h, c in spans),
                    affected_samples=sum(h-l for l, h, c in spans),
                    affected_rejected=sum(removed[l:h].sum() for l, h, c in spans),
                    newly_affected_rejected=sum(newly_removed[l:h].sum() for l, h, c in spans),
                    neighbour_samples=2*margin*len(spans),
                    neighbour_lost=sum(removed[l-margin:l].sum()+removed[h:h+margin].sum()
                                       for l, h, c in spans),
                    newly_neighbour_lost=sum(newly_removed[l-margin:l].sum() +
                                            newly_removed[h:h+margin].sum()
                                            for l, h, c in spans),
                ))
    return rows
