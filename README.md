# CLEAR: Curvature-based Local Estimation for Artifact Rejection

HABS Hackathon, Team 34.

CLEAR removes invalid and locally inconsistent pupil measurements without training, smoothing or interpolation. The [reproduction notebook](reproduce_method.ipynb) implements the selected method independently of the research code. The [report](report/README.md) contains the mathematical analysis, exploratory data analysis and experiments.

## Selected configuration

| Parameter | Value |
|---|---:|
| Valid pupil diameter | 1–9 mm |
| Blink difference threshold | 5 × 95th percentile of finite nonzero differences |
| Blink duration | 50–500 ms |
| Merge gap | 5 ms |
| Mask margin | 20 ms |
| Local stencil | 5 points |
| Adaptive threshold | 0.977 quantile |
| Minimum eligible scores | 40 |
| Fixed fallback | 0.293 mm |

Stage 1 masks invalid and blink-related samples using the corrected elapsed-time rule. Stage 2 fits a line to the four neighbors of each eligible center and rejects observations whose absolute prediction residual exceeds the recording-eye threshold. Accepted values remain unchanged.

On the corrected joint held-out panel, CLEAR retains 97.688% of observed samples and covers 50.626% of suspicious-jump episodes. This is the highest coverage among the six compared policies. The full-cohort benchmark gives a median runtime of 11.37 ms per recording. These results are retrospective and do not establish natural-artifact detection accuracy.

## Reproduce

Use Python 3.12 and install the pinned dependencies:

    python -m pip install -r requirements.txt

Run the notebook from the repository root. It accepts a HABS BDF with its record map, or a CSV containing time_s, pupildiameter_left and pupildiameter_right (seconds and millimeters). The two bundled P001 recordings are pilot examples, not independent validation data.

To run the regression suite:

    python -m unittest discover -s tests -v

## Research experiments

Run from the repository root with the CURATED dataset available at /data. Use a fresh output directory. The complete suite:

    python -m src.pupillometry.experiments.full_experiments /data out/full --n-jobs 12

Individual workflows:

| Experiment | Module under src.pupillometry |
|---|---|
| Nine-method quality study | experiments.study |
| Matched-retention validation | validation.run, validation.summary |
| Eye geometry and EDA | diagnostics.geometry_report |
| Historical neighborhood ablation | experiments.curvature_experiments |
| Three-point adaptive calibration | experiments.adaptive_experiments |
| Joint three/five-point comparison | experiments.joint_curvature |
| Held-out robustness | experiments.joint_robustness |
| Synthetic blink benchmark | experiments.blink_synthetic |
| Runtime and memory | benchmarks.efficiency |
| Full-cohort timing aggregation | benchmarks.efficiency_cohort |
| Statistical uncertainty | evaluation.uncertainty |

Use python -m MODULE --help for each command. The historical nine-method panel, three-point methods and 3/5/7/9-point ablations remain because they establish the comparisons in the paper. They are not alternative default settings for CLEAR.

The root process.py is the HABS entry point. Its current default runs joint calibration and robustness. The full mode runs all HABS experiments. The manual submission workflow also supports the ten-shard full-cohort timing panel. Ordinary pushes do not submit HABS jobs.

## Source layout

    reproduce_method.ipynb       Selected CLEAR method
    process.py                   HABS entry point
    src/pupillometry/
      config.py                  Method settings and comparison registry
      frozen_curvature.py        Reference settings for experiments
      data/                      Eye stream loading and timing
      processing/                CLEAR and comparator masks
      evaluation/                Metrics and statistical inference
      validation/                Matched retention and synthetic injections
      experiments/               Calibration, ablation and robustness
      diagnostics/               Geometry and exploratory analysis
      benchmarks/                Runtime, memory and scaling
    tests/                       Regression tests
    docs/                        Experimental protocols
    report/                      Manuscript and reproducible figures

## Protocols

- [Dataset and timebase](DATASET.md)
- [CLEAR, mask correction and comparison methods](docs/METHOD.md)
- [Three-pillar evaluation and matched retention](docs/EVALUATION.md)
- [Curvature calibration, ablation and robustness](docs/CURVATURE_EXPERIMENTS.md)
- [Geometry and exploratory analysis](docs/PUPIL_GEOMETRY.md)
- [Synthetic blink benchmark](docs/BLINK_SYNTHETIC.md)
- [Computational efficiency](docs/EFFICIENCY.md)
- [Statistical uncertainty](docs/UNCERTAINTY.md)
- [Full experiment suite](docs/FULL_EXPERIMENTS.md)

The HABS eye timestamps are reconstructed from export metadata, not recovered hardware timestamps. The historical and corrected blink-mask panels have different provenance. Raw-speed episodes are artifact proxies, and controlled injections are not natural artifact labels. No emotion decoding, stimulus-locked physiological analysis or external validation is claimed. Do not redistribute participant-level data or traces outside the dataset agreement.
