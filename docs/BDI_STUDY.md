# Binocular differential innovation study

The question is whether BDI selectively suppresses eye-specific disturbances while preserving shared pupil dynamics and usable observations. The original nine methods plus the moving-average rejection stage of Ong et al. give **ten fixed-threshold methods**. The new competitor uses only diameter and timestamps. Its threshold comes from the paper. No settings were selected using the reported pilot outcomes. [Ong et al. (2025), §2.7](https://doi.org/10.3390/s25154737)

## Evidence and scope

The P001 smoke test used both checked-in recordings. The larger local pilot searched 27 CURATED recordings, processed nine from P001, P002, P004 and P047, and skipped 18 without an eye stream. All four people belong to the original calibration cohort. A full-cohort run and an independent participant holdout are pending. Study mode uses the eye clock throughout.

| ID | Experiment and output | Execution |
| --- | --- | --- |
| A0 | Regression suite and P001 end-to-end pilot | Local |
| A1 | Ten methods on identical recording-eyes, with participant distributions in `participant_outcomes.csv` | Local pilot only |
| A2 | Participant-balanced retention and suspected jump coverage, with the nondominated methods in `pareto.csv` and `pareto.png` | Local pilot |
| A3 | Signed unilateral and shared spikes and unilateral 100 ms and 1 s steps across all ten methods in `paired_injections.csv` | Local pilot |
| A4 | Shared 0.25 mm, 2 s pulse, newly rejected samples, peak retention, amplitude and peak-time errors in `synthetic_pulses.csv` | Local pilot |
| A5 | Shared linear interpolation on 100 and 200 ms gaps in spans accepted by all ten, with RMSE, MAE and success in `synthetic_gaps.csv` | Local pilot |
| A6 | Observed retention, finite coverage, longest valid/missing runs, and usable complete 2 s windows in `quality.csv` | Local pilot |
| B1 | Five rankings at 97/98/99% retention. Eligible counts, coverage and exclusions are in `bdi_budget_summary.csv` and `bdi_budgets.csv` | Local pilot |
| B2 | Single-eye curvature and direct disagreement are fixed baselines. Three further runs remove the local-peak gate, set the dominance margin to zero, or use the fixed scale floor | Local pilot |
| B3 | One-factor sensitivity around the frozen defaults. The three parameter grids share one default run. Results are in `sensitivity_participants.csv` | Local pilot |
| B4 | Shared pulse, unequal amplitude, interocular delay, different linear drift, asymmetric noise, correlated noise, missing fellow-eye observations and shared artifacts in `simulated_robustness.csv` | Controlled simulation |
| B5 | Within-participant BDI-minus-comparator differences for the three pillars, paired means, medians, 95% intervals and sample sizes in `bdi_paired.csv` | Local pilot |
| C1–C5 | Spatial pupil maps, optical axis, eye center, geometry-conditioned rejection and blocked regression in the geometry report | Local pilot |
| C6 | Within-task, within-participant retention and coverage in `task_participants.csv` | Local pilot |
| C7 | BDI decisions under export and effective-rate grids in `bdi_timebase_sensitivity.csv` and controlled simulations at 60, 120 and 240 Hz | Local pilot and simulation |

### How to interpret the comparisons

- **Fixed masks.** Finite inputs supply the retention denominator. Suspected jump coverage uses speed-defined raw episodes. Pareto dominance requires at least as much retention and coverage, and a strict gain on at least one. Frontier coordinates give equal weight to participants with both outcomes for every method.
- **Injected artifacts.** Every method sees the same baseline-valid sites and signed 0.6 mm perturbations. Spike target eyes alternate across pairs of signs. Spikes affect one sample, steps form rectangular offsets. Comparisons use newly rejected samples relative to each method’s original decisions. Event, affected-sample and center rejection have separate denominators. Collateral loss uses originally retained samples within the adjacent 100 ms flanks. The uninjected fellow eye is reported separately. Shared-spike detection can be useful for common-mode corruption but counts against specificity to unilateral disturbances.
- **BDI rankings.** Rank the absolute centered interocular innovation divided by its recording scale, after local-peak and eye-attribution criteria and before the fixed rejection threshold. In `binocular_all_valid`, each comparator ranks its own defined scores on initially valid samples. In `attributed_peaks`, every comparator is restricted to positions BDI can attribute to that eye. A target is infeasible for everyone if any comparator lacks sufficient defined scores. Targets refer to all originally finite samples. The original three-method validation scopes remain available through the separate validation command.
- **Sensitivity.** Removing the dominance margin still requires a strictly dominant eye. The fixed-scale ablation uses the configured 0.01 mm floor with the default multiplier. Retention, residual discontinuities/min and pulse loss are reported for every variant. The simulation uses 20 seeded noise realizations, with paired subsampling across rates. It checks the detector conditional on the supplied masks. The recording-based timing test reruns the entire production mask.
- **Uncertainty.** Positive paired differences mean a larger metric for BDI. Whether that is desirable depends on the metric. Intervals use 4,000 paired participant bootstrap resamples. Four pilot participants provide little information about population uncertainty. Gap errors condition on successful reconstruction after the original masks have been computed. A two-second window is usable at 80% finite coverage. Task strata use recording categories only.

## Local pilot findings

All 57 regression tests passed. Both the P001 study and the larger local pilot completed. Values below are participant means for the four-person pilot at the fixed operating points. Pulse rejection is the percentage of previously retained, injected smooth-response samples newly masked.

| Method | Observed retention (%) | Raw jump coverage (%) | Residual jumps/min | Pulse rejection (%) | Usable 2 s windows (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 100.00 | 0.00 | 317.25 | 0.00 | 100.00 |
| mask_only | 100.00 | 0.01 | 317.23 | 0.00 | 100.00 |
| mask_speed_mad | 98.49 | 12.36 | 286.74 | 0.00 | 99.75 |
| mask_size_zscore | 98.01 | 16.01 | 278.30 | 0.18 | 98.29 |
| mask_curvature | 97.77 | 29.35 | 236.96 | 0.00 | 99.20 |
| mask_binocular_innovation | 99.71 | 3.49 | 313.63 | 0.00 | 100.00 |
| mask_binocular_disagreement | 98.75 | 13.26 | 287.11 | 0.00 | 100.00 |
| mask_loess | 91.45 | 73.31 | 94.20 | 0.14 | 91.02 |
| mask_kret_filter | 95.40 | 40.57 | 199.93 | 0.02 | 97.52 |
| mask_moving_average | 98.46 | 9.05 | 298.61 | 0.03 | 99.73 |

BDI lay on the two-objective Pareto frontier. Relative to moving-average rejection it kept an additional 1.26 percentage points of observations (paired bootstrap 95% interval 0.11 to 2.41) and covered 5.56 percentage points fewer suspected jumps (−11.12 to 0.002). Keeping 98% of input observations in the broader matched comparison gave coverage of 27.31% for curvature, 21.59% for BDI, 19.86% for speed, 19.27% for size and 14.90% for moving average. All 18 recording-eyes were feasible at this target.

On the injected eye, BDI caught 77.60% of unilateral spikes. For shared spikes, 0.39% of injected eye observations were newly rejected at the spike. Curvature scored 96.09% and 95.96% on the respective tests. BDI kept all 143 originally retained smooth pulse peaks counted across eyes and lost 0 of 53,242 eligible pulse samples. Its 100 ms / 200 ms downstream gap RMSE was 0.0653 / 0.0663 mm, with 100% reconstruction success for both durations. Injections provide evidence about selectivity under the specific amplitudes and durations tested.

Removing the local-peak gate reduced BDI retention from 99.71% to 99.22%. Using the fixed 0.01 mm scale floor reduced retention to 96.43%. Switching between the export and effective-rate grids changed zero decisions over 1,624,706 finite eye observations in these recordings. In the controlled simulation, the target-eye spike was detected in every tested realization with an available fellow eye and a unilateral spike; BDI abstained at every tested spike center with a missing fellow eye or an identical shared spike. This simulation used a 0.6 mm impulse and the specified noise settings.

## Reproduce

From the study worktree, use Python 3.12 with the pinned requirements.

```bash
python -m unittest discover -s tests -q
python -m starting_notebooks.pupillometry.study sample out/P001-study --participant P001
python -m starting_notebooks.pupillometry.study ../habs-pretraitement-biosignaux-34/sample out/ten-method-study
python -m starting_notebooks.pupillometry.geometry_report ../habs-pretraitement-biosignaux-34/sample out/geometry-pilot --task all --max-recordings 27 --max-plots 1
```

On a full dataset mount, study mode with no participant filter evaluates the full eligible cohort. Add `--held-out` for the prespecified exclusion of all four calibration participants. Geometry runs separately. The published historical curvature-only run has different candidate sets and supplies no full-cohort results for this BDI comparison.
