"""Bounded-noise localization and quantile-budget simulations (Stage 2 only)."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.pupillometry.config import PupilConfig
from src.pupillometry.curvature import adaptive_curvature_threshold, curvature_error, local_linear_loo_score

POINTS = (3, 5, 7, 9)
DENSITIES = (0., .005, .01, .023, .05, .10, .20)
RATIOS = (0., .025, .05, 1/13, .10, .15, 4/17, .30, .5, .75, 1., 1.5, 2., 2.5, 3.)
AMPLITUDES = (2., 4., 5., 6., 7., 8., 10., 12., 16., 20., 25., 30.)


def localization_bound(points, curvature_scale, eta):
    r = (points-1)//2
    return 2*(curvature_scale*(r+1)*(2*r+1)/12+2*eta)/(1-1/(2*r))


def phase_diagram(seed=42, trials=256):
    """Common nine-point support; bounded uniform noise and quadratic physiology.

    A fixed midpoint cutoff tests the sufficient interval, while strict rank
    separation tests whether *some* cutoff exists. Neither calibrates CLEAR.
    """
    rng = np.random.default_rng(seed)
    eta = .01
    offsets = np.arange(-8, 9)
    noise = rng.uniform(-eta, eta, (trials, len(offsets)))
    signs = rng.choice([-1, 1], size=(trials, 1))
    impulse_sign = rng.choice([-1, 1], size=trials)
    rows = []
    for ratio in RATIOS:
        s = 4 + signs*(ratio*eta/2)*offsets**2
        for amplitude in AMPLITUDES:
            x = s+noise
            x[:, 8] += impulse_sign*amplitude*eta
            for k in POINTS:
                r = k//2
                windows = sliding_window_view(x, k, axis=1)
                score = np.abs(windows[..., r] -
                               (windows[..., :r].sum(-1)+windows[..., r+1:].sum(-1))/(2*r))
                score = score[:, 4-r:13-r]  # centers 4..12 in every stencil
                spike, other = score[:, 4], np.delete(score, 4, axis=1).max(axis=1)
                margin = spike-other
                cutoff = amplitude*eta*(1+1/(2*r))/2
                success = (other <= cutoff) & (spike > cutoff)
                bound = localization_bound(k, ratio*eta, eta)/eta
                certified = amplitude > bound+1e-12
                if certified and not success.all():
                    raise AssertionError("Sufficient localization certificate violated")
                rows.append(dict(points=k, curvature_noise_ratio=ratio, amplitude_noise_ratio=amplitude,
                                 bound_noise_ratio=bound, certified=certified, trials=trials,
                                 midpoint_success_pct=100*success.mean(),
                                 rank_separation_pct=100*(margin>0).mean(),
                                 median_margin_mm=float(np.median(margin))))
    return pd.DataFrame(rows)


def prevalence_truth(n, fraction, pattern, rng):
    """Truth on common interior centers; isolated sites spaced >= 5 samples."""
    truth = np.zeros(n, bool)
    m = round(fraction*(n-4))
    if not m:
        return truth
    if pattern == "isolated":
        grid = np.arange(2+rng.integers(5), n-2, 5)
        truth[rng.choice(grid, m, replace=False)] = True
    elif pattern == "clustered":
        # Contiguous blocks of up to ten samples, chosen without replacement.
        blocks = rng.permutation((n-4)//10)
        ids = (2+10*blocks[:, None]+np.arange(10)).ravel()[:m]
        truth[ids] = True
    else:
        raise ValueError(pattern)
    return truth


def confusion(truth, predicted, eligible):
    a = truth & eligible
    p = predicted & eligible
    return dict(eligible=int(eligible.sum()), positives=int(a.sum()),
                rejected=int(p.sum()), tp=int((p&a).sum()), fp=int((p&~a).sum()),
                fn=int((a&~p).sum()), tn=int((eligible&~a&~p).sum()))


def prevalence_trials(seed=42, trials=64):
    """Known synthetic masks, no Stage 1 or natural-artifact accuracy claim."""
    rng = np.random.default_rng(seed)
    cfg = PupilConfig()
    t = np.arange(2004)/200
    rows = []
    for trial in range(trials):
        baseline = 4+.2*np.sin(2*np.pi*.4*t+rng.uniform(0, 2*np.pi))
        baseline += rng.uniform(-.02, .02, len(t))
        for pattern in ("isolated", "clustered"):
            for prevalence in DENSITIES:
                truth = prevalence_truth(len(t), prevalence, pattern, rng)
                signs = rng.choice([-1, 1], size=len(t))
                for amplitude in (.1, .5):
                    x = baseline+truth*amplitude*signs
                    for k in (3, 5):
                        score = curvature_error(t,x) if k==3 else local_linear_loo_score(t,x)
                        cutoff, status = adaptive_curvature_threshold(score, "mask_curvature5_quantile", cfg)
                        eligible = np.isfinite(score)
                        predicted = score > cutoff
                        counts = confusion(truth, predicted, eligible)
                        a, m = counts["positives"], counts["rejected"]
                        clean = eligible & ~truth
                        strict = bool(a and clean.any() and score[truth&eligible].min()>score[clean].max())
                        if strict and counts["tp"] != min(a,m):
                            raise AssertionError("Strict ranking theorem violated")
                        rows.append(dict(trial=trial, pattern=pattern, prevalence=prevalence, amplitude_mm=amplitude,
                                         points=k, quantile=cfg.curvature_quantile, status=status,
                                         strict_separation=strict, **counts))
    frame = pd.DataFrame(rows)
    div = lambda num, den: 100*num/den.where(den>0)
    frame["precision_pct"] = div(frame.tp,frame.rejected)
    frame["recall_pct"] = div(frame.tp,frame.positives)
    frame["f1_pct"] = div(2*frame.tp,2*frame.tp+frame.fp+frame.fn)
    frame["false_positive_pct"] = div(frame.fp,frame.fp+frame.tn)
    frame["rejected_pct"] = div(frame.rejected,frame.eligible)
    frame["recall_ceiling_pct"] = div(np.minimum(frame.rejected,frame.positives),frame.positives)
    return frame
