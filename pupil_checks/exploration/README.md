# Exploration (before the full run)

How we got to the cleaning methods in `pupil_checks/`: first look at P001, then 10 people,
then timing, geometry and all ideas compared. Open `REPORT.html` for every plot explained
and which initial ideas survived. Full-dataset results are in `../results_run9/RESULTS.md`.

| Folder | What |
| --- | --- |
| `REPORT.html` | full write-up of every check |
| `plots/` | every plot in the report, numbered by step |
| `scripts/` | the code, run in order 00 -> 06 (local, outputs to `~/data_checks/`) |
| `results_10_people/` | per-person numbers from the 10-person check |

Run locally (data in `~/data/PREPROCESSED` and `~/data/labels_train.csv`):

```bash
python pupil_checks/exploration/scripts/03_multi_check.py   # downloads 10 people
python pupil_checks/exploration/scripts/04_timing_check.py
python pupil_checks/exploration/scripts/05_geometry_check.py
python pupil_checks/exploration/scripts/06_all_ideas.py
```
