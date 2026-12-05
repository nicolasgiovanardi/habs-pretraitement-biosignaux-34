# CLEAR: HABS Team 34 research report

> **Repository asset status:** The LaTeX sources and figure assets are included. Figure 1 uses the supplied `figures/approach_overview.png`. The earlier vector schematic `figures/pipeline.pdf` is retained as an archival alternative asset. The compiled PDF is generated locally.

`main.tex` is the main manuscript (ten main-content pages in the current build), `appendix.tex` contains the technical supplement, with the concise EDA in `eda.tex` and detailed protocols, tables and spatial diagnostics in `eda_appendix.tex`, additional experimental tables in `additional_evidence.tex`, and `figures/` contains twenty-three vector PDF figures and the original supplied CLEAR approach overview PNG (retained as a source asset). `references.bib` contains 12 journal references and three explicitly labeled software/event documentation sources. `main.tex` has a self-contained `thebibliography` to permit compilation without BibTeX.

## Compile

From the repository root, compile:
    latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report/main.tex

The PDF is written to `report/main.pdf`. To build with pdfLaTeX directly, run twice in this directory:

    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    pdflatex -interaction=nonstopmode -halt-on-error main.tex

The report includes the unmodified official CVPR author-kit `cvpr.sty` from revision [12909ae](https://github.com/cvpr-org/author-kit/tree/12909ae), and uses it with page numbers enabled. The local `cvpr_compat.sty` remains an offline fallback only. The current PDF uses the official style. The manuscript allows top-of-column figures, uses explicit page boundaries for the main sections, and places dense supplementary plots at full text width. This is a hackathon report, not a claim of CVPR publication or submission.

## Regenerate plots

With Python, NumPy, pandas and Matplotlib installed:

    python make_figures.py /path/to/habs-available-experiment-results.zip /path/to/habs-full-cohort-compute-and-uncertainty.zip

The second archive supplies `efficiency-full-cohort/runtime_summary.csv`, the ten shard-level `scaling_summary.csv` files, and `uncertainty-final/uncertainty_pointwise_and_bands.csv`. Scaling curves use the median of the ten shard medians. The final uncertainty archive provides full-cohort efficiency BCa intervals and simultaneous bands. Its historical curvature/adaptive inputs are not used in place of corrected-mask joint quality inference. All result plots come from the supplied results. Figure 1 uses the supplied illustrative PNG; the unused alternative schematic is no longer regenerated. Both figure scripts use print-sized typography, high-contrast colors, and marker/line or hatch encodings for grayscale distinction where relevant. The impulse-response illustration is mathematical rather than experimental. Results are not redistributed in this source bundle. The main paper separates corrected-mask, historical and separate timing panels. No raw HABS data or participant-level exports are included.

## Reproduce the research extension

    python make_extension_figures.py /path/to/extensions --cohort
    python make_extension_tables.py /path/to/extensions

These commands regenerate the extension figures and the tables used in Section 8 and Appendix H from the completed corrected-mask extension CSVs. The completed workflow is [HABS run 45837567562](https://github.com/nicolasgiovanardi/habs-pretraitement-biosignaux-34/actions/runs/45837567562), clean source revision `1e69ca9`, 26 November 2026. The cohort consists of 105 retrospective held-out participants, 394 recordings and 788 recording-eyes; 786 recording-eyes attain every matched-retention budget. Use `--cohort` only with verified real-cohort outputs. The pilot does not support population inference.

## Reproduce exploratory analysis

    python make_eda_figures.py /path/to/habs-available-experiment-results.zip

The script regenerates seven aggregate EDA plots using the historical geometry outputs and corrected-mask study summaries. Correlations, blocked regressions, gaze maps, eccentricity rejection and artifact-instruction summaries retain their historical-mask provenance. Timing and raw-quality summaries use the 1,390-recording corrected study. No individual traces or participant-level CSVs are included.

## Decisions and remaining verification

- CLEAR, the five-point adaptive quantile configuration (q=0.977, Q5 in the experimental plots), is the selected method in the paper, supported by both the historical and completed corrected-mask 3/5/7/9-point matched-retention grids and retrospective corrected-mask joint results. This does not claim an independently held-out external evaluation or a new quantile calibration.
- Author line uses HABS Hackathon -- Team 34. Individual names/affiliations and the official dataset citation were not supplied, so none were invented.
- reproduce_method.ipynb is the compact stage-wise reproduction notebook. It uses the starting-notebook loader and documents the selected corrected-mask Q5 configuration.
- The source compiles using pdfLaTeX and the official CVPR author-kit style. The main text occupies pages 1--10; Section 8 summarizes the completed extension. References and appendices begin on page 11 (28 total pages). Appendix A gives the selected configuration; B consolidates theoretical justification and controlled synthetic checks; C--F contain protocols, robustness, efficiency and historical ablations; G contains extended EDA including the exploratory post-CLEAR gaze analysis (G.6); H contains additional experimental evidence and corrected-mask extension results.

The partial full-run manifest is incomplete. Corrected quality inference uses the joint-specific results, not the historical curvature/adaptive uncertainty inputs. The original synchronization notice is not publicly archived in the available materials. The dataset notes and supplied record maps document the inputs. A peer-reviewed dataset publication could not be verified.

## Citation audit

The abstract defines CLEAR and reports rounded quantitative results; the introduction and related-work subsection cite the external background. Published sources cover physiology, blink artifacts, gaze distortion, the preprocessing baselines, and BCa and Holm inference. The upstream blink routine and NumPy quantile convention are linked as software documentation, not as research papers. HABS official bibliographic details remain unverified. The organizers' synchronization notice is identified as project communication. All original experimental findings and mathematical derivations remain attributed to this project.

## Contribution disclosure

Generative tools assisted code, tests, plots and manuscript drafting. The supplied overview displayed in Figure 1 is an illustrative generated graphic.
