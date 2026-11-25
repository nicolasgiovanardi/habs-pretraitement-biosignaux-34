# Frozen external evaluation protocol

> **Blink-mask version 2:** All current workflows use corrected elapsed-time
> gap merging and a nonzero finite-difference quantile. Historical results
> and operating-point calibration used the earlier mask. The old fixed
> cutoff 0.293 mm, quantile 0.977 and three-point MAD multiplier 8 are retained
> as reference settings, not revalidated by this code change. See
> [BLINK_MASK.md](BLINK_MASK.md) for the exact behavior and rerun requirements.

The previously analyzed HABS participants (including the 105 retrospective
evaluation participants) cannot provide pristine external validation.
This protocol freezes the three operating points before evaluating a new
cohort: fixed 0.293 mm, recording-eye quantile 0.977, and recording-eye
median + 8 unscaled MAD. The three-point operator is unchanged; the
common mask has changed to version 2. Multiplier 8 is a historical HABS
reference from the old mask, not a completed version-2 calibration.
The version-2 protocol never selects parameters on external data.

An independent participant cohort is required. No external cohort is bundled
or claimed to have been evaluated. New names or identifiers alone are not
evidence of new subjects. The data custodian must document independence
from all HABS participants and confirm the recordings were not used to
design, select or tune the method, thresholds, metrics or evaluation
protocol. Reusing HABS, even with a new random split, is retrospective.

## Input contract

Use one CSV per recording with columns time_s, pupildiameter_left and
pupildiameter_right, in seconds and millimeters, with finite strictly
increasing timestamps and NaN/empty diameter values for missing samples.
No interpolation, time conversion, diameter conversion or implicit
resampling is done. Preserve the actual acquisition timestamps if available;
document any reconstructed timebase. If a device only reports arbitrary
pupil units or pixels, these frozen millimeter rules cannot be directly
validated. Do not estimate a unit conversion from test outcomes.

Provide an input manifest outside the results directory. Illustrative
schema (replace all placeholders with documented facts and actual hashes):

    {
      "protocol_id": "habs-curvature-three-point-v2",
      "cohort_id": "independent-cohort-id",
      "provenance": "dataset version, acquisition protocol, and source",
      "participant_independence_basis": "how disjointness and non-use were checked",
      "independent_of_habs": true,
      "previously_used_for_method_development": false,
      "sampling_time_source": "documented timebase",
      "diameter_measurement_source": "device and calibration in millimeters",
      "time_unit": "s",
      "diameter_unit": "mm",
      "recordings": [
        {"participant":"external-001","recording":"session1","path":"r1.csv","sha256":"<actual 64 hex characters>"},
        {"participant":"external-002","recording":"session1","path":"r2.csv","sha256":"<actual 64 hex characters>"}
      ]
    }

Use stable pseudonymous participant IDs across sessions, relative CSV paths,
and SHA-256 of exact file bytes (e.g. sha256sum r1.csv). Manifest requires
at least two different participants; this is a minimum software condition,
not an adequate scientific sample size. Lock the complete eligible cohort
inventory and the protocol before looking at results. The runner rejects
duplicate recording keys, paths and content hashes, verifies each file
against the manifest hash, and refuses an output directory containing files.
These checks do not independently verify participant disjointness or
prevent intentional relabeling or repeated evaluation. Keep the frozen
revision, manifest and original results. Document all exclusions before
evaluation, not after looking at the scores.

## Run

    python -m starting_notebooks.pupillometry.external_validation \
        /independent_cohort/manifest.json out/external --n-jobs 3

No calibration or parameter override is exposed. The local threshold
is recomputed for each recording-eye, including the perturbed inputs,
as part of the frozen unsupervised algorithm. Compare on identical
inputs using the HABS adaptive experiment's three-pillar metrics and
synthetic spikes, steps and pulses. Equal participant weights, 4000 paired
bootstrap replicates (seed 42) and pointwise percentile intervals are
unchanged. Retention >=97% and incremental pulse rejection <=0.1% are
reported descriptively, not used to select a new threshold. Neither these
checks nor nonsignificant retention differences establish equivalence.

## Outputs

- external_recordings.csv: recording-eye counts, thresholds and fallback statuses.
- external_participants.csv: participant-level metrics.
- external_summary.csv: cohort averages, defined denominators and target checks.
- external_paired_differences.csv: paired estimates and 95% intervals.
- external_inventory.csv: input recording IDs and content hashes.
- external_metadata.json: frozen config, cohort provenance, manifest digest,
  and explicit provider-declared (not independently verified) independence.
- external_report.md: summary with interpretation limits.

No natural artifact labels are provided by this protocol. Success on an
independent cohort would support external generalization of the same
proxy and synthetic metrics, not prove physiological validity. A new
dataset is necessary to resolve the retrospective-cohort limitation;
the protocol itself does not resolve it.
