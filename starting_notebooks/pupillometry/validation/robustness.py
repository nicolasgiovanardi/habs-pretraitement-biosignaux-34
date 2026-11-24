"""Known-ground-truth binocular controls at three synthetic sampling rates."""
import numpy as np
import pandas as pd
from ..processing.binocular import differential_innovation_masks


def robustness_grid(config, repeats=20):
    rows = []
    for seed in range(repeats):
        rng = np.random.default_rng(seed)
        # Use the same continuous response and subsampled high-rate noise for each rate.
        noise = rng.normal(size=(2, 240 * 16))
        for hz in (60, 120, 240):
            t = np.arange(16 * hz) / hz
            a, b = noise[:, ::240//hz]
            def pulse(tau):
                return .25 * np.cos(np.clip(t-tau, -1, 1) * np.pi / 2) ** 2
            for case in ("shared", "unequal_amplitude", "delay", "affine_drift", "unequal_noise",
                         "correlated_noise", "missing_right", "shared_artifact"):
                left = 4. + pulse(8) + .01*a
                right = 4. + pulse(8)
                if case == "unequal_amplitude":
                    right -= .4 * pulse(8)
                if case == "delay":
                    right += pulse(8.05) - pulse(8)
                if case == "affine_drift":
                    right += .08 + .005*t
                if case == "correlated_noise":
                    right += .01*(.8*a + .6*b)
                else:
                    right += (.04 if case == "unequal_noise" else .01)*b
                indices = np.arange(2, 15, 2)*hz
                if case == "missing_right":
                    right[indices] = np.nan
                masks = (np.zeros(len(t), bool), ~np.isfinite(right))
                before = differential_innovation_masks(t, left, right, *masks, config)
                left[indices] += .6
                if case == "shared_artifact":
                    right[indices] += .6
                after = differential_innovation_masks(t, left, right, *masks, config)
                pulse_region = np.abs(t-8) < 1
                rows.append(dict(seed=seed, rate_hz=hz, scenario=case, sites=len(indices),
                    left_detected=int((after[0] & ~before[0])[indices].sum()),
                    right_detected=int((after[1] & ~before[1])[indices].sum()),
                    baseline_pulse_region_masked=int((before[0] | before[1])[pulse_region].sum()),
                    pulse_region_samples=int(pulse_region.sum())))
    return pd.DataFrame(rows)
