# Part 2 — NHANES 2009–2018 (public US survey data)

Project 14: a complete hyper-parameter optimisation pipeline (`GridSearchCV`, `RandomizedSearchCV`, plus an
Optuna/TPE Bayesian search) with stratified K-fold cross-validation, applied to the problem studied in
*Bader et al., "Detecting depression severity using weighted random forest and oxidative stress biomarkers",
Sci. Rep. 14:16328 (2024)*, on real, public data: the US CDC's *National Health and Nutrition Examination Survey*.
The deliverable report (in French) lives in `report/rapport.pdf`; everything else (code, comments, docs) is in English.

This folder is self-contained: it has its own code, data, results, figures, report and notebook. Run every command
from inside this folder (`cd part2_nhanes`).

## Data

* **Source:** five survey cycles (2009–2010 … 2017–2018), 40 public SAS-transport files (~91 MB) from the CDC, fetched by
  `scripts/00_download_and_build.py` and assembled by `src/nhanes.py` (DEMO, DPQ, BIOPRO, CBC, GHB, DIQ, BPQ, MCQ files, merged on `SEQN`).
* **Table:** 23,028 adults (29,167 with all files → 26,045 with a valid PHQ-9 → 23,028 complete cases). One row per person, **no imputation**.
* **Target:** PHQ-9 score (sum of the 9 items). Binary: PHQ-9 > 4. Four classes: 0–4 / 5–13 / 14–20 / ≥ 21 (the article's thresholds).
* **Predictors:** 17 routine blood markers (`BIO`) and 7 clinical variables; `ALL` = both (24 variables). Antidepressant use is not included.
* **Experiments** use a stratified 8,000-adult sample (an RBF-SVM scales like n²): 5,600 train / 2,400 test.

Settings are named `nhanes-<task>-<features>`, e.g. `nhanes-binary-ALL`, `nhanes-multi-BIO`.

## What this part does

1. **Reproduces the article's protocol**: 70/30 stratified split, standardisation, six classifiers (LR, RF, KNN, SVM, NB, ANN),
   class-weighted variants (WLR, WRF, RF-SMOTE), binary and 4-class tasks, blood markers only vs all features,
   permutation importance, Friedman + Conover tests.
2. **Improves it** with explicit, comparable hyper-parameter searches (grid / random / Bayesian) and before-vs-after measurements
   incl. run time, an extra weighted gradient-boosting model (WHGB), nested cross-validation giving paired scores, bootstrap CIs,
   and paired statistical tests (Wilcoxon, Nadeau–Bengio corrected t, Friedman/Conover).
3. **Checks the data**: shuffled labels (AUC must be ≈ 0.5) and leave-one-cycle-out (`results/nhanes_checks.json`).

## Main findings (details and numbers in `report/rapport.pdf`)

| | Result |
|---|---|
| Ceiling | best test AUC 0.636 (LR, binary); nested-CV AUC of every model and variant between 0.52 and 0.64; blood markers alone ≈ 0.60 |
| Validity checks | shuffled labels 0.50; leave-one-cycle-out 0.58 / 0.60 vs random CV 0.58 / 0.61 (blood only / all features): no leakage |
| Effect of tuning (nested CV, paired tests) | significant gains for KNN, ANN, WHGB, WRF, RF, RF-SMOTE (+0.014 to +0.049 AUC, binary, all features); none for LR/WLR; the SVM loses 0.011 |
| Weighted RF | not better than the plain RF or RF-SMOTE; by default LR ≥ RF |
| Grid vs Random vs Optuna | equivalent quality at comparable budget; random search needs fewer fits than the grid |
| Rare classes | the 84 moderate and 19 severe test cases are not recognised by the models inspected in the confusion matrices (default RF, tuned WRF) |

Interpretation: routine blood markers and clinical history carry little information about depression severity.
An AUC of 0.6 is close to chance: **do not use the model clinically.**

## Bibliography

The bibliography (`report/references.pdf`) was checked against Crossref and the publishers' pages.

## Notebook

`notebooks/nhanes_walkthrough.ipynb` is an English walkthrough (data, validity checks, pipeline and models, baseline, tuning
before/after, confusion matrices / ROC / learning curves, nested CV and statistical tests, feature importance, conclusions).
It **loads the saved results** from `results/`, so it runs in about two minutes, and includes one *LIVE* cell that reruns the real
pipeline (it reproduces the saved numbers exactly). The notebook ships with its outputs already executed.

It must run in the Python environment where `../requirements.txt` is installed. On the development machine the default
`python3` Jupyter kernel is Python 3.12 (without these libraries) while the libraries are in Python 3.13, so register the
right kernel once and select it:

```bash
python -m ipykernel install --user --name depression-wrf --display-name "Python (depression-wrf)"
```

## Layout

```
data/raw/                  the 40 CDC files (re-downloadable; not meant to be committed)
data/nhanes_phq9.csv       analysis table (23,028 adults)
src/                       config, NHANES loader (nhanes.py), data/sample/split, model zoo + search spaces, metrics, plotting
scripts/00_download_and_build.py      download the CDC files + build the analysis table
scripts/01_eda_and_checks.py          EDA figures + validity checks
scripts/02_holdout_experiments.py     default / grid / random / optuna on the 70/30 split
scripts/03_nested_cv.py               nested CV (5x2 outer, randomized-search inner) -> paired scores
scripts/04_statistical_tests.py       Wilcoxon, t, Nadeau-Bengio, Friedman + Conover
scripts/05_diagnostics_and_figures.py confusion matrices, ROC, learning curves, importance, bootstrap CIs
scripts/06_make_report_tables.py      LaTeX tables generated from results/*.csv
results/                   all numeric outputs (CSV / JSON / joblib) and run logs
figures/                   figures used in the report (PDF + PNG)
report/                    French report (LaTeX): rapport.tex, sections/, tables/, references.tex
notebooks/                 walkthrough notebook (loads saved results + live demo cell)
run_all.py                 runs the whole pipeline
```

## Reproduce

```bash
pip install -r ../requirements.txt  # exact versions used (Python 3.13.2)
python run_all.py                   # ~10 h on a 12-thread CPU (the nested CV is ~7.5 h of it); or run the scripts one by one
cd report && pdflatex rapport.tex && pdflatex rapport.tex
```

The LaTeX sources (`*.tex`, including the generated `report/tables/`) are git-ignored and kept locally only; the PDFs are tracked.

All random seeds are fixed to 42 (sample, splits, estimators, searches, Optuna). Pipelines fit the scaler and SMOTE
inside each CV fold. Quick smoke test: `python scripts/02_holdout_experiments.py --quick --settings nhanes-binary-ALL`.

## Protocol summary

| Item | Setting |
|---|---|
| Sample | stratified 8,000 of 23,028 adults (seed 42) |
| Hold-out split | 70 / 30, stratified on the 4-class target, seed 42 (test set used once per model) |
| Search CV | stratified 5-fold on the training part; objective = ROC-AUC (macro OvR for 4 classes) |
| Grid / Random / Optuna | full grid (see `src/models.py`) / 30 draws / 30 TPE trials (WRF only) |
| Nested CV | outer 5 folds × 2 repeats; inner randomized search, 15 candidates, 5-fold |
| Metrics | accuracy, weighted precision/recall/F1, macro-F1, balanced accuracy, ROC-AUC, PR-AUC |
| Tests | paired t, Nadeau–Bengio corrected t, Wilcoxon (Holm), Friedman + Conover |
