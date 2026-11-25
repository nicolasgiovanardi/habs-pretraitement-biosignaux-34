# Full experiment suite


Run all implemented HABS workflows in one invocation:

    python -m src.pupillometry.experiments.full_experiments /data out/full --n-jobs 12

The HABS entrypoint process.py supports RUN = "full". Its default is
"calibrated_robustness", which runs joint calibration and robustness.
The "all" mode reproduces the original study, validation and geometry subset.
Use a new or empty output directory outside the dataset. No results are
written into the source dataset or committed to GitHub.

## Stages

- blink_synthetic/: generated complete and partial blink-like disturbances,
  clean, smooth and spike controls; mask ablations, template comparator,
  parameter sensitivity, event/sample metrics and seed-bootstrap intervals.
  See [BLINK_SYNTHETIC.md](BLINK_SYNTHETIC.md). No HABS inputs are used.
- study/: original nine-method batch, three pillars, gap/pulse tests,
  signed synthetic artifact probes, paired comparisons and Pareto plots.
  This descriptive historical comparison includes pilots.
- validation/: matched retention, synthetic artifact tests, timing audit,
  original confidence intervals and paired differences; excludes pilots.
- geometry/: all CURATED tasks and recordings, geometry associations and
  blocked time-versus-geometry analysis; includes pilots. One diagnostic
  recording plot by default, not a limit on analyzed recordings.
- curvature/: threshold, amplitude/duration, neighborhood (3/5/7/9),
  sampling, noise/missingness, retrospective threshold generalization,
  and cohort-size scaling; excludes pilots.
- adaptive/: original three-point MAD calibration and held-out comparison.
- joint_curvature/: five-point MAD calibration against frozen three-point
  variants, matched-policy paired intervals, Holm and retention tests.
- joint_robustness/: held-out three/five-point sampling-rate, noise/dropout/gap,
  and full signed amplitude-duration morphology grids; fixed, quantile and
  independently calibrated MAD policies; sampling also includes dt-squared
  thresholds. Paired participant intervals and Holm-adjusted contrasts.
  See [CURVATURE_EXPERIMENTS.md#joint-robustness](CURVATURE_EXPERIMENTS.md#joint-robustness).
- efficiency/: all nonpilot eye recordings (0 means unlimited) and all six
  synthetic sizes, five repeats, one warmup, separate traced allocation.
  Five-point fixed and quantile are included; five-point MAD is included
  only when the joint development calibration yields a feasible lambda.
  Never substitute the three-point lambda. The panel is 14 methods if
  selected, otherwise 13; no fastest-method assertion.
- uncertainty/: postprocessing on completed curvature, adaptive,
  and efficiency results. Joint curvature already
  produces its own inference; original validation retains its historical
  pooled-ratio intervals. Cohort-size scaling remains subsampling ranges.

The full run does not re-run the batch separately because study already
includes it. Existing original methods and thresholds are unchanged;
five-point methods are tested in joint curvature, robustness and timing, not silently
substituted in the legacy nine-method study or geometry panel. Pilot
exclusion and metric estimands differ by historical workflow, so compare
only matched panels. HABS is retrospective. Synthetic probes are not
natural artifact labels. No independent validation cohort is analyzed.

## Resource controls

The full benchmark is deliberately substantially more expensive than the
standalone 40-recording default. Execution is sequential across stages;
parallelizable stages use --n-jobs, timing remains single process.
Use --efficiency-max-recordings 40 for a capped timing panel,
--efficiency-repeats to change repeated calls, --no-memory to disable
allocation tracing, --geometry-max-plots 0 to suppress geometry images,
and --bootstrap-repeats (at least 1000) to change uncertainty replicates.
These switches are logged in full_manifest.json. Other stages remain
full-cohort; MAX_RECORDINGS does not cap the full mode.

## Failure accounting

full_manifest.json is atomically updated at each stage transition and
records timing, status, directory, selected multiplier and error details.
Independent stages continue after a stage exception. Validation summary
is blocked if validation fails; uncertainty uses successful inputs only.
If joint calibration fails, joint robustness is blocked; if only MAD has no
feasible candidate, fixed and quantile robustness still run. If joint
calibration fails or no candidate is feasible, timing still
includes fixed/quantile five-point methods, not uncalibrated MAD.
A failed required stage causes the suite to raise at the end, after
writing full_report.md and preserving completed stage output on disk.
An interrupted execution may leave the current stage marked running.
The suite does not implement automatic resume or overwrite existing output.
Per-stage skipped recordings and geometry errors remain in their own
outputs; completed status means the workflow returned, not that every
recording was usable.
