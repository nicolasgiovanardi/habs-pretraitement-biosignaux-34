# Computational efficiency protocol

> **Blink-mask version 2:** All current workflows use corrected elapsed-time
> gap merging and a nonzero finite-difference quantile. Historical results
> and operating-point calibration used the earlier mask. The old fixed
> cutoff 0.293 mm, quantile 0.977 and three-point MAD multiplier 8 are retained
> as reference settings, not revalidated by this code change. See
> [BLINK_MASK.md](BLINK_MASK.md) for the exact behavior and rerun requirements.

Benchmark eleven methods through clean_pupil: the original nine pipelines and
both adaptive curvature variants, using the frozen HABS calibration (MAD
multiplier 8, quantile 0.977). Identical two-eye inputs and original comparator
settings are used. --original-only reproduces the original nine-method panel. Raw and
mask_only are cost controls, not artifact-equivalent competitors. This is
implementation-level efficiency, not a comparison of optimized external
packages or the full published reconstruction pipelines.

## Real HABS recordings

Run sequentially in one process, with supported BLAS/OpenMP thread pools
limited to one thread. Visit participants in a seeded shuffled round-robin
order (one recording each before a second), skipping only explicitly missing
oculometry. The default stops after 40 successfully processed recordings;
--max-recordings 0 benchmarks all selected recordings. The four original
pilot IDs are excluded unless --include-pilot is passed.

Each recording is loaded once outside measurement. Use the full input
DataFrame, both eyes, one warmup per method and five repeated timed calls by
default. Randomize method order for each round. Collect garbage before each
timed call; time wall-clock and process CPU using nanosecond clocks.
The timed region includes the shared mask, method-specific detector (including full recording-eye
adaptive threshold estimation), output
DataFrame allocation and binocular mean. It excludes BDF loading, garbage
collection before measurement, metrics, plotting and allocation tracing.

In a separate untimed pass measure incremental peak tracemalloc bytes above
the pre-call baseline. This includes traced Python and allocator-integrated
NumPy allocations, but can miss other native allocations; it is NOT peak RSS.
The peak includes the output still live at return. Use --no-memory to skip
this pass. Memory is measured once per recording-method, not five times.

Aggregate repeats by median within recording and method. Sum those medians
within participant. Speedup is competitor time divided by curvature time;
a ratio greater than one favors curvature. Report the geometric mean across
participants and paired 95% percentile bootstrap intervals (4000 resamples,
seeded; no CI with one participant). Also report median and p95 recording
runtime, CPU time, throughput (both-eye sample slots per second including
missing observations), peak traced allocations, and retention on the same
input. Bootstrap intervals are pointwise, not simultaneous, and conditional
on the benchmark panel. The original fixed-curvature speedup columns are retained
for tracking compatibility. runtime_curvature_pairwise.csv additionally reports
paired geometric mean speedups and intervals for each curvature variant versus
every other method. scaling_curvature_pairwise.csv reports analogous ratios at
each synthetic size (no bootstrap interval for a single synthetic trace).
Do not claim superiority to methods with intervals
overlapping one or faster controls; this is not a matched-quality experiment.

## Signal-length scaling

Generate one deterministic two-eye synthetic signal at 200 Hz containing
smooth changes, noise, spikes and gaps. Benchmark nested prefixes of
1k, 5k, 10k, 50k, 100k and 250k time samples per eye with the same warmup,
repeat, ordering and allocation protocol. Fit an empirical log(runtime)
versus log(length) slope. It describes this finite-size panel; it is not an
asymptotic complexity proof. The synthetic frame has only pupil/time columns,
so compare methods within the synthetic panel, not its absolute timings to
the full HABS frames. The fixed-stencil curvature score is analytically
O(N) time and O(N) vectorized auxiliary space; a streaming score needs
constant state, excluding output and the common blink detector.

## Tracking repeated runs

Every completed benchmark writes performance_run.csv (current run only) and
appends the same rows to performance_tracking.csv in the output directory.
Use --tracking-csv PATH to keep one persistent history across separate output
directories. Each row identifies its run UUID, UTC start time, Git revision,
hardware, dependency versions, configuration, seed, repeats, and measurement
panel. The real HABS panel contains one row per method; the synthetic panel
contains one row per method and prefix size. Real-panel SHA-256 hashes the
processed recording IDs and sample counts, not the raw signal values. Synthetic
panel identity includes the seed, sampling rate and complete prefix-size grid.
Real-panel timings are recording medians and throughput is pooled; synthetic
timings are repeat medians at a single size. The speedup column is relative to
curvature in both panels, with participant bootstrap intervals only for real
recordings. Missing/inapplicable measurements stay blank.

The history is replaced atomically after a successful run; earlier rows are
preserved, duplicate run IDs and incompatible headers are rejected. Use only
one writer per history file; simultaneous benchmark processes are not supported.
The eleven-method panel and nine-method panel are different benchmark
conditions; do not combine timings from separate runs as if paired.
Compare like-for-like panels, hardware, configuration and software; do not
interpret differences between unmatched datasets or machines as regressions.
Per-run details are overwritten if the same output directory is reused.

## Output

- performance_run.csv and performance_tracking.csv: consolidated current run and cumulative history.
- runtime_trials.csv: raw real-recording timing rounds.
- runtime_recordings.csv: per-recording medians.
- runtime_summary.csv: participant-paired speedup and efficiency metrics.
- runtime_participant_speedups.csv: paired ratios for each participant.
- runtime_curvature_pairwise.csv, scaling_curvature_pairwise.csv: all three curvature references.
- scaling_trials.csv, scaling_summary.csv, scaling_slopes.csv.
- runtime_skipped.csv and runtime_metadata.json (versions, hardware, seed,
  thread pools, configuration and Git revision when available).
- runtime_report.md and runtime_comparison.png, curvature_speedup.png,
  memory_comparison.png and memory_scaling.png (if enabled), runtime_scaling.png.

No natural artifact labels, videos or synchronized events are used. Timing
and quality are separate outcomes: faster execution alone does not imply
better artifact detection. Do not report a hardware-independent speedup.

Five-point candidates can optionally be included after separate calibration:

    python -m starting_notebooks.pupillometry.efficiency DATA OUT --five-point-mad-multiplier SELECTED_VALUE

This runs fourteen methods and adds five-point speedup references. The
existing eleven-method benchmark remains the default. See JOINT_CURVATURE.md.
