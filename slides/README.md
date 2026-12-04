# CLEAR Beamer presentation

Default Beamer theme, 16:9. The presentation contains exactly 20 frames (including the title), without an appendix. Backup source files are retained separately and are not compiled or included in the portable source bundle.

Compile from the repository root:

    latexmk -cd -pdf -interaction=nonstopmode -halt-on-error slides/main.tex

Source:
- main.tex: 20 main frames and presentation settings.
- appendix.tex: retained backup source (not included in the presentation).
- appendix_tables.tex: retained backup tables (not compiled).
- references.tex: retained backup references (not compiled).
- make_backup.py: regenerates the tables and references from report/.
- make_figures.py: regenerates the slide-specific blink and prevalence plots from existing aggregate results.

The presentation reuses the report's original figures. The portable source ZIP contains every figure needed for compilation; in that bundle, run latexmk -pdf main.tex from the extracted directory. No raw data are needed to compile it.

Main findings use the corrected-mask retrospective HABS results. Historical-mask panels are explicitly identified. The presentation does not claim natural-artifact accuracy or external validation.
