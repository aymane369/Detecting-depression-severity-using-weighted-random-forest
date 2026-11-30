# Project 14 — hyper-parameter optimisation for depression-severity classification (weighted random forest)

A complete hyper-parameter optimisation pipeline (`GridSearchCV`, `RandomizedSearchCV`, Optuna/TPE) with stratified
K-fold cross-validation, applied to the problem studied in *Bader et al., "Detecting depression severity using weighted
random forest and oxidative stress biomarkers", Sci. Rep. 14:16328 (2024)*. The work is split in **two independent
studies**, one per dataset. Each folder is self-contained — its own code, data, results, figures, French report and
notebook — and the two never import from each other.

| Folder | Dataset | French report |
|---|---|---|
| [`part1_supplied_csv/`](part1_supplied_csv/) | the CSV supplied with the assignment | `part1_supplied_csv/report/rapport.pdf` |
| [`part2_nhanes/`](part2_nhanes/) | public NHANES 2009–2018 survey data (CDC) | `part2_nhanes/report/rapport.pdf` |

Start with the README of the part you are interested in.

## Shared at the root

* `requirements.txt` — the Python environment used by both parts (Python 3.13.2).
* The assignment and source documents: `Projet14.pdf`, `structureETconsignes.pdf`, `reference artical.pdf`.

## Quick start

```bash
pip install -r requirements.txt

cd part1_supplied_csv && python run_all.py     # ~1-2 h on a 12-thread CPU
cd ../part2_nhanes    && python run_all.py     # ~10 h on a 12-thread CPU (downloads ~91 MB from the CDC first)
```

Both parts ship with their computed results, so the figures, tables, notebooks and reports can be rebuilt without
rerunning the experiments (see each part's README). Reports and code comments follow the course language rule: the reports
are in French, everything else is in English.
