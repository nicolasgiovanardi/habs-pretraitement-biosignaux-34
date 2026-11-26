"""Shared curvature experiment grids, scores, event sites and cohort utilities."""
import numpy as np
import zlib
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import resample_poly
from src.evaluation.metrics import discontinuities, jump_coverage
from src.pupillometry.curvature import curvature_error, speed, speed_threshold
from src.pupillometry.loader import load_pupil_recording
from src.pupillometry.masking import artefact_mask, contiguous_runs
from time import sleep


THRESHOLDS_MM = (0.05, 0.10, 0.15, 0.20, 0.293, 0.40, 0.60, 0.80)
TARGET_RATES_HZ = (50, 75, 100, 125, 150)
AMPLITUDES_MM = (0.05, 0.10, 0.20, 0.293, 0.40, 0.50, 0.75, 1.00)
DURATIONS_S = (0.025, 0.05, 0.10, 0.25, 0.50)
WINDOW_POINTS = (3, 5, 7, 9)
NOISE_FRACTIONS = (0.0, 0.01, 0.02, 0.05, 0.10)
MISSING_FRACTIONS = (0.01, 0.05, 0.10, 0.20)
BLOCK_GAPS_S = (0.05, 0.10, 0.20, 0.50)
TARGET_RETENTION = (97, 98, 99)
CURVATURE_THRESHOLD_MM = 0.293


def _base_signal(t, x, config):
    base_invalid = artefact_mask(t, x, config)
    valid = np.isfinite(x) & ~base_invalid
    score = curvature_error(t, np.where(valid, x, np.nan))
    return base_invalid, valid, score


def _quality(t, x, base_invalid, score, threshold, config):
    observed = np.isfinite(x)
    extra = np.isfinite(score) & (score > threshold)
    removed = base_invalid | extra
    retained = observed & ~removed
    output = x.copy()
    output[removed] = np.nan
    raw_limit = speed_threshold(speed(t, x), config.speed_mad_multiplier)
    total, covered, coverage = jump_coverage(t, x, raw_limit, removed)
    residual = discontinuities(t, output, raw_limit)
    return dict(
        threshold_mm=float(threshold),
        observed_samples=int(observed.sum()),
        baseline_valid_samples=int((observed & ~base_invalid).sum()),
        score_eligible_samples=int(np.isfinite(score).sum()),
        retained_samples=int(retained.sum()),
        retained_pct=(100*retained.sum()/observed.sum() if observed.any() else np.nan),
        curvature_rejected_samples=int(extra.sum()),
        curvature_rejected_pct=(100*extra.sum()/observed.sum() if observed.any() else np.nan),
        raw_jump_episodes=total, covered_jump_episodes=covered,
        jump_coverage_pct=coverage,
        residual_discontinuities=residual["residual_discontinuities"],
        residual_jumps_per_min=residual["residual_discontinuity_rate_per_min"],
        valid_pair_exposure_s=residual["evaluated_pair_duration_s"],
        score_eligible_pct=(100*np.isfinite(score).sum()/
                            max(1, (observed & ~base_invalid).sum())),
    )


def _score_at(t, x, valid, indices):
    """Evaluate the production three-point residual only at requested centers."""
    indices = np.asarray(indices, dtype=int)
    result = np.full(len(indices), np.nan)
    good = (indices > 0) & (indices < len(x)-1)
    pos = np.flatnonzero(good)
    if not len(pos):
        return result
    i = indices[pos]
    good_local = valid[i-1] & valid[i] & valid[i+1]
    pos = pos[good_local]
    i = indices[pos]
    if len(i):
        w = (t[i]-t[i-1])/(t[i+1]-t[i-1])
        predicted = x[i-1] + w*(x[i+1]-x[i-1])
        result[pos] = np.abs(x[i]-predicted)
    return result


def _select_sites(t, valid, score, threshold, max_sites=4, guard_s=0.75):
    dt = float(np.median(np.diff(t)))
    guard = max(4, int(np.ceil(guard_s/dt)))
    stride = max(2*guard+1, int(round(1.5/dt)))
    centers = np.arange(guard+1, len(t)-guard-1, stride)
    safe = valid & np.isfinite(score) & (score <= threshold)
    candidates = (centers[sliding_window_view(safe, 2*guard+1)[centers-guard].all(axis=1)].tolist()
                  if centers.size else [])
    if len(candidates) > max_sites:
        candidates = [candidates[i] for i in
                      np.linspace(0, len(candidates)-1, max_sites).astype(int)]
    return candidates


def artifact_wave(shape, width):
    if shape == "ramp":
        return np.linspace(0., 1., width)
    if shape == "oscillation":
        return np.sin(np.linspace(0., 2*np.pi, width))
    return 1.


def event_counts(spans, newly, before, flank, first=0, stop=None):
    """Common event/center/affected/flank counts; bounds follow each protocol."""
    stop = len(newly) if stop is None else stop
    rows = []
    for c, a, b in spans:
        left, right = max(first, a-flank), min(stop, b+flank)
        rows.append((int(newly[left:right].any()), int(newly[c]), b-a,
                     int((~before[a:b]).sum()), int(newly[a:b].sum()),
                     a-left+right-b, int((~before[left:a]).sum()+(~before[b:right]).sum()),
                     int(newly[left:a].sum()+newly[b:right].sum())))
    keys = ("detected", "center_new", "affected", "affected_initial", "affected_new",
            "neighbors", "neighbor_initial", "neighbor_new")
    return dict(events=len(spans), **dict(zip(keys, np.asarray(rows, dtype=int).reshape(-1, 8).sum(axis=0))))


def resample_valid_runs(x, valid, ratio):
    """SciPy polyphase resampling on each valid segment, never across gaps."""
    for start, stop in contiguous_runs(valid):
        if stop-start >= 20:
            y = resample_poly(x[start:stop], ratio.numerator, ratio.denominator, padtype="line")
            if len(y) >= 12:
                yield start, y


def _participant_seed(seed, participant):
    return (int(seed)+zlib.crc32(participant.encode("utf-8"))) % (2**32)


def load_curvature_recording(path):
    """Retry PyEDFlib's cannot-open error on the HABS data mount."""
    for delay in (1, 3, 8):
        try:
            return load_pupil_recording(path)
        except OSError as exc:
            if exc.errno != 123:
                raise
            print(f"Retrying oculometry read in {delay}s: {path.name}", flush=True)
            sleep(delay)
    return load_pupil_recording(path)


def split_participants(participants, seed=42, development_fraction=.70):
    participants = sorted(set(participants))
    if len(participants) < 2:
        return set(participants), set()
    rng = np.random.default_rng(seed)
    shuffled = np.array(participants, dtype=object)
    rng.shuffle(shuffled)
    n_dev = min(len(participants)-1, max(1, int(round(development_fraction*len(participants)))))
    return set(shuffled[:n_dev].tolist()), set(shuffled[n_dev:].tolist())
