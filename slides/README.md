# CLEAR Beamer presentation

Default Beamer theme, 16:9. The presentation contains 32 frames (including the title), without an appendix. Optional backup drafts remain local and are not part of the compiled presentation or portable source bundle.

Compile from the repository root:

    latexmk -cd -pdf -interaction=nonstopmode -halt-on-error slides/main.tex

Source:
- main.tex: 32 main frames and presentation settings.
- make_example.py: generates a synthetic trace using CLEAR (run from repository root with python -m slides.make_example).
- make_figures.py: regenerates the slide-specific blink, prevalence and quantile plots from existing aggregate results.

The presentation reuses the report's original figures. The portable source ZIP contains every figure needed for compilation; in that bundle, run latexmk -pdf main.tex from the extracted directory. No raw data are needed to compile it.

Main findings use the corrected-mask retrospective HABS results. Panels using the original mask are explicitly identified. Detection accuracy for real artifacts and generalization to other datasets remain unverified.
