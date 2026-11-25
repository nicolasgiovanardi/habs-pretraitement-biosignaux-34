# Joint three/five-point curvature experiment

> **Blink-mask version 2:** All current workflows use corrected elapsed-time
> gap merging and a nonzero finite-difference quantile. Historical results
> and operating-point calibration used the earlier mask. The old fixed
> cutoff 0.293 mm, quantile 0.977 and three-point MAD multiplier 8 are retained
> as reference settings, not revalidated by this code change. See
> [BLINK_MASK.md](BLINK_MASK.md) for the exact behavior and rerun requirements.

A five-point stencil uses the center and four neighbors (two on either
side). Fit a local least-squares line to the neighbors, then score the
absolute residual at the center. On a uniform grid the prediction is the
mean of the four neighbors. On irregular grids use the actual local times.
All five samples must survive the common mask and be finite. No missing
neighbor is bridged and no rejected sample is imputed. The original
three-point method and nine-method batch are unchanged.

Run:

    python -m starting_notebooks.pupillometry.joint_curvature DATA OUT --n-jobs 3

HABS entrypoint: RUN = "joint_curvature". Exclude original pilot participants
by default, use the original 70/30 participant split and seed 42. A one-person
smoke run with --include-pilot --max-recordings 1 has no held-out results.
The cohort was previously examined; this is retrospective, not external.

Compare three-point fixed 0.293 mm, quantile 0.977 and MAD multiplier 8
against five-point fixed 0.293 mm (same absolute cutoff diagnostic, not a
calibrated five-point operating point), quantile 0.977 and a separately
calibrated MAD multiplier. Reuse the original MAD grid and select on
development participants only: maximize incremental spike-center detection
subject to participant mean retention >=97% and incremental smooth-pulse
loss <=0.1%; break ties by higher jump coverage then larger multiplier.
If no candidate is feasible, omit five-point MAD from evaluation.
The three-point MAD multiplier is frozen from the completed HABS study.
The five-point fallback remains the numerical 0.293-mm cutoff when the
adaptive threshold degenerates; report fallback counts. No automatic
production promotion.

All candidates use identical raw inputs, baseline masks and proxy-clean
probe sites (chosen with the original fixed three-point detector, not
candidate-specific acceptance). Rerun baseline masks and adaptive thresholds
after each perturbation. Add the newly rejected samples among initially
retained neighbors at offsets -2,-1,+1,+2 of injected spikes as a collateral
loss metric; all candidates share these positions. Score eligibility is
finite stencil scores divided by observed samples. Five-point neighborhoods
can lose eligibility near gaps without rejecting those centers: retention
alone is not detection opportunity. The prior matched-retention ablation
restricted scores to common support; this experiment measures deployed
eligibility and retention, not exact matched budgets.

Use equal participant weights after pooling counts. Evaluate paired effects
of five minus three within each policy (fixed, quantile, MAD). Compute
pointwise percentile and BCa bootstrap intervals, approximate simultaneous
bands on complete-case participants, and Holm-adjusted paired t tests
across the available policy contrasts within metric. Retention NI, TOST
and joint jump-coverage superiority/retention NI use the same exploratory
0.5 pp margin and Holm across policy contrasts within test family.
The interval and test limitations in UNCERTAINTY.md apply. Synthetic probes
and raw jump proxies are not natural artifact labels.

Outputs: joint_development_{recordings,participants,summary}.csv,
joint_five_point_calibration.csv, joint_heldout_{recordings,participants,summary}.csv,
joint_intervals.csv, joint_paired_contrasts.csv, joint_retention_tests.csv,
joint_split.csv, joint_skipped.csv, joint_metadata.json and joint_report.md.

The five-point production methods are mask_curvature5, mask_curvature5_quantile
and mask_curvature5_mad. The last requires an explicit
PupilConfig(curvature5_mad_multiplier=selected_value); it never silently
uses the three-point lambda. After selecting lambda, the existing efficiency
runner can time all 14 methods on the same panel:

    python -m starting_notebooks.pupillometry.efficiency DATA OUT \
        --five-point-mad-multiplier SELECTED_VALUE

Without that flag the existing eleven-method panel is unchanged.
The frozen external protocol is still three-point only; five-point external
evaluation requires freezing its own selected operating point before new data.
