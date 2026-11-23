# Validation audit: post-23 November 2026 changes

For the optional binocular differential method, see [BINOCULAR_METHOD.md](BINOCULAR_METHOD.md).
For three additional comparator masks, see [COMPETITOR_BASELINES.md](COMPETITOR_BASELINES.md).
The new `competitor_quality.csv` file compares all methods at their declared
fixed thresholds; it is **not a matched-retention comparison**.

This note distinguishes new diagnostic code from historical results recorded on
23 November 2026. The published-in-repository results in README.md were produced
with the earlier protocol at commit
[`ffb99bcb`](https://github.com/XuananLe/habs-pretraitement-biosignaux-34/commit/ffb99bcbafeea1e7387aa0d251ee3ca556889fd8).
**Changing a validation protocol does not retroactively change its measurements.**
Re-execute the changed code on the full CURATED dataset before reporting new
coverage percentages or intervals. The included sample is not the full cohort.

## Matched-retention estimands

`validation/budgets.py` now writes two separately identified scopes:

- `common_triples`: the original, shared subset where the center and its
  immediate neighbors pass the common initial mask. This is a controlled
  conditional ranking comparison and retains comparability with the original
  reported protocol.
- `all_valid`: every initially valid sample is an eligible location for
  ranking. Each method can rank only those of these locations where its own
  score is defined. A participant/recording/eye/retention cell is deemed
  infeasible **for all methods** if even one method cannot achieve the target
  without assigning arbitrary priority to undefined scores.

At each scope and retention target, all three methods remove the same
number of originally finite observations, with the same baseline mask and
shared stochastic tie ordering. The size ranking still deliberately omits the
production SD gate: these are ranking comparisons, not identical deployed
pipelines. `retention_curve.csv` and `paired_differences.csv` include
`scope` and cannot be silently pooled across scopes.

## Injection stress tests

`validation/injections.py` now tests isolated spikes, approximately
0.1-second steps, approximately 1-second sustained steps, and approximately
1-second smooth positive dilation pulses. All methods receive the same injected
sites within each experimental context. At most 16 locations per eye/recording
are selected in fully accepted contexts and eight in contexts with rejection
in nearby flanks but an accepted injection center.

Output contains `context`, plus both the post-injection rejection counts and
**newly** rejected counts relative to that method's original mask.
The latter are essential in preflagged contexts: otherwise a detector could be
credited for an observation it had already rejected before injection.
`injection_summary.csv` reports both kinds and does not pool contexts.
The clean-window selection remains a conditional synthetic test, and neither
injection context is an independent reference for natural sensor artifacts.

## Reconstructed timebase

The BDF + sidecar loader still estimates a *uniform export timebase*, because
per-sample acquisition timestamps are not provided in these files. It now
reports `timebase_grid_drift_s`, the difference between the exported grid
endpoint and the endpoint predicted from the sidecar's effective sample rate.
This is a **consistency diagnostic, not a bound on real timestamp error**.
The validation run writes `timing_audit.csv` for every processed recording.
The optional `--max-rate-discrepancy-pct` causes an explicit error on recordings
whose reconstructed and effective rates disagree above the specified value.
Without a specified tolerance, mismatches are reported but not excluded.

## Independent blinded review

The scripts can create two reviewer packets and score returned, independently
completed sheets. `validation/ratings.py` additionally writes
`review_consensus.csv` and `review_method_descriptives.csv`. A case is
called adjudicated only if **both** reviewers agree on either
`likely artefact` or `plausible signal`. Uncertain votes and disagreement
remain unresolved. Agreement is not external ground truth, and group-stratified,
participant-balanced sampling prevents unweighted review fractions from being
interpreted as population-level artifact-detection precision.

No human ratings have been supplied or fabricated by these code changes.
Independent artifact-label validation and precise acquisition timestamps
remain unavailable until external evidence is provided.

## Test execution

A separate GitHub Actions workflow executes:

```sh
python -m unittest discover -s tests -v
```

These synthetic regression tests verify score invariants, paired budgets,
separate reporting scopes, injection accounting, review validation, and
strict HABS dispatch. The full HABS execution workflow remains manual.
