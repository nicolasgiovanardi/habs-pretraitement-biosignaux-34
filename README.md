# CLEAR: Curvature-based Local Estimation for Artifact Rejection

HABS Hackathon, Team 34.

CLEAR removes invalid and locally inconsistent pupil measurements without training, smoothing or interpolation. The [reproduction notebook](reproduce_method.ipynb) implements the selected method independently of the research code. The research report contains the mathematical analysis, exploratory data analysis and experiments.

## Report and presentation

- [Research report (PDF)](report/main.pdf)
- [Presentation (PDF)](slides/main.pdf)
- [Dataset manuscript (PDF)](docs/Dataset_Paper.pdf)

## Use of AI

The original idea behind CLEAR, its core methodology and the research procedure were developed by our team. We used AI primarily to assist with implementing and running experiments, with additional support for code testing, figures and report drafting.

AI helped us conduct a substantial number of experiments within the limited time of the hackathon. This allowed us to compare methods more thoroughly, test our assumptions and draw better-supported conclusions from the experimental results. Our team remains responsible for the scientific decisions and interpretation of the results.

## Selected configuration

| Parameter | Value |
|---|---:|
| Valid pupil diameter | 1–9 mm |
| Blink difference threshold | 5 × 95th percentile of finite nonzero differences |
| Blink duration | 50–500 ms |
| Merge gap | 5 ms |
| Mask margin | 20 ms |
| Local neighborhood | 5 points |
| Adaptive threshold | 0.977 quantile |
| Minimum eligible scores | 40 |
| Fixed fallback | 0.293 mm |

Stage 1 masks invalid and blink-related samples using the corrected elapsed-time rule. Stage 2 fits a line to the four neighbors of each eligible center and rejects observations whose absolute prediction residual exceeds the recording-eye threshold. Accepted values remain unchanged.

On the corrected joint held-out panel, CLEAR retains 97.688% of observed samples and covers 50.626% of suspicious-jump episodes. This is the highest coverage among the six compared policies. The full-cohort benchmark gives a median runtime of 11.37 ms per recording. These results are retrospective and do not establish natural-artifact detection accuracy.

## Reproduce

Use Python 3.12 and install the pinned dependencies:

    python -m pip install -r requirements.txt

Run the notebook from the repository root. It accepts a HABS BDF with its record map, or a CSV containing time_s, pupildiameter_left and pupildiameter_right (seconds and millimeters). The two bundled P001 recordings are pilot examples, not independent validation data.

## Research experiments

Run from the repository root with the CURATED dataset available at /data. Use a fresh output directory. The complete suite:

    python -m src.experiments.full /data out/full --n-jobs 12

Individual workflows:

| Experiment | Command module under src |
|---|---|
| Nine-method quality study | experiments.comparison |
| Matched-retention validation | experiments.validation, experiments.validation_summary |
| Eye geometry and EDA | experiments.geometry |
| Neighborhood ablation | experiments.ablation |
| Joint three/five-point calibration | experiments.calibration |
| Historical three-point calibration | experiments.calibration --adaptive-only |
| Held-out robustness | experiments.robustness |
| Synthetic blink benchmark | experiments.blink |
| Runtime and memory | experiments.efficiency |
| Full-cohort timing aggregation | experiments.efficiency_cohort |
| Statistical uncertainty | evaluation.uncertainty |

Use python -m MODULE --help for each command. The historical nine-method panel, three-point methods and 3/5/7/9-point ablations remain because they establish the comparisons in the paper. They are not alternative default settings for CLEAR.

The root process.py is the HABS entry point. Its current default runs joint calibration and robustness. The full mode runs all HABS experiments. The manual submission workflow also supports the ten-shard full-cohort timing panel. Ordinary pushes do not submit HABS jobs.

## Source layout

    reproduce_method.ipynb       Selected CLEAR method
    process.py                   HABS entry point
    src/
      pupillometry/
        clear.py                 Two-stage preprocessing (default: CLEAR)
        masking.py               Invalid samples and blink masking
        curvature.py             Local linear scores and thresholds
        config.py                Selected and comparison settings
        loader.py                Eye stream loading and timing
        baselines/               Trend-based and binocular competitors
      experiments/
        ablation/                Neighborhood, threshold and perturbation studies
        calibration/             Adaptive and joint curvature calibration
        robustness/              Held-out perturbation experiments
        blink/                   Synthetic blink benchmark
        comparison/              Nine-method comparison and preservation
        geometry/                Eye geometry and exploratory diagnostics
        efficiency/              Runtime, scaling and cohort aggregation
        validation/              Matched-retention and artifact injection studies
        extensions/              Corrected baseline, quantile and synthetic theory experiments
        full.py                  Complete suite
      evaluation/
        metrics/                 Quality and preservation measures
        uncertainty/             Bootstrap, paired inference and result tables
        reporting.py             Short Markdown summaries
    docs/
      Dataset_Paper.pdf          Dataset manuscript
    report/
      main.pdf                   Research report
      main.tex                   LaTeX manuscript
      figures/                   Report figures
    slides/
      main.pdf                   Presentation PDF (15 slides)
      main.tex                   Beamer source
      make_example.py            Reproduce the synthetic example

Python modules are kept short, with a target of 200 lines.
Larger experiments separate scientific probes, participant summaries and run orchestration.
Each experiment package exposes its run commands through __main__.py and
__init__.py. Internal helpers live in their defining modules. The two legacy
aggregation commands remain available.

The package entry point is clean_pupil(frame) in src/pupillometry/clear.py.
It defaults to the selected five-point quantile method. Comparison scripts
explicitly choose other methods. No pymovements installation is required. The experiments use NumPy,
SciPy, pandas, scikit-learn, statsmodels and joblib rather than a separate
experiment framework. Historical time-window LOESS and BCa/band protocols
are preserved to reproduce the published comparisons.

## Build the report and presentation

From the repository root, with LaTeX and latexmk installed:

    latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report/main.tex
    latexmk -cd -pdf -interaction=nonstopmode -halt-on-error slides/main.tex

The existing figure files are sufficient to compile both documents. No raw HABS data are required for compilation.

## Documentation

- [Dataset and timebase](DATASET.md)

The HABS eye timestamps are reconstructed from export metadata, not recovered hardware timestamps. The historical and corrected blink-mask panels have different provenance. Raw-speed episodes are artifact proxies, and controlled injections are not natural artifact labels. No emotion decoding, stimulus-locked physiological analysis or external validation is claimed. Do not redistribute participant-level data or traces outside the dataset agreement.
