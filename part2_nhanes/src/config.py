"""Central configuration of the NHANES study: paths, seeds, experimental design constants, variables."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"                 # public CDC files (SAS transport), fetched by scripts/00_download_and_build.py
DATA_PATH = ROOT / "data" / "nhanes_phq9.csv"   # analysis table built from the raw files (src/nhanes.py)
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "report"
TABLE_DIR = REPORT_DIR / "tables"

# ---------------------------------------------------------------- reproducibility
SEED = 42

# ---------------------------------------------------------------- protocol (follows the source article)
TEST_SIZE = 0.30          # 70 % train / 30 % hold-out test (Bader et al., 2024)
CV_FOLDS = 5              # 5-fold stratified CV inside the training set for the searches
N_ITER_RANDOM = 30        # candidates sampled by RandomizedSearchCV
N_TRIALS_OPTUNA = 30      # same budget for the Bayesian (TPE) search

# nested CV used for the statistical tests (outer loop)
NESTED_OUTER_FOLDS = 5
NESTED_OUTER_REPEATS = 2  # 5 x 2 = 10 paired outer scores per model
NESTED_INNER_ITER = 15    # RandomizedSearchCV candidates in each inner loop

# ---------------------------------------------------------------- variables
TARGET_COL = "PHQ-9-Score"   # sum of the nine PHQ-9 items, 0-27

# routine blood markers linked to inflammation / oxidative stress / metabolism
BIOMARKERS = ["albumin", "bilirubin", "uric_acid", "ggt", "alt", "ast", "alp", "ldh", "creatinine",
              "cholesterol", "wbc", "neutrophil_pct", "lymphocyte_pct", "nlr", "platelets", "hemoglobin", "hba1c"]
# clinical history
CLINICAL = ["age", "sex_male", "diabetes", "diabetes_med", "hypertension", "ht_med", "cvd"]
FEATURE_SETS = {
    "BIO": BIOMARKERS,             # blood markers only
    "ALL": BIOMARKERS + CLINICAL,  # blood markers + clinical history
}
# French labels used in the figures and tables of the (French) report
FEATURE_FR = {
    "albumin": "Albumine", "bilirubin": "Bilirubine", "uric_acid": "Acide urique", "ggt": "GGT", "alt": "ALT",
    "ast": "AST", "alp": "Phosph. alcalines", "ldh": "LDH", "creatinine": "Créatinine", "cholesterol": "Cholestérol",
    "wbc": "Leucocytes", "neutrophil_pct": "% neutrophiles", "lymphocyte_pct": "% lymphocytes", "nlr": "Rapport N/L",
    "platelets": "Plaquettes", "hemoglobin": "Hémoglobine", "hba1c": "HbA1c", "age": "Âge", "sex_male": "Sexe masculin",
    "diabetes": "Diabète", "diabetes_med": "Médic. diabète", "hypertension": "Hypertension",
    "ht_med": "Médic. hypertension", "cvd": "Mal. cardiovasc.",
}

N_SAMPLE = 8000   # stratified random subsample (seed SEED) for tractability: an RBF-SVM is O(n^2); None = all rows

# PHQ-9 severity bins used by the article: 0-4 / 5-13 / 14-20 / >=21
PHQ_BINS = [-1, 4, 13, 20, 99]
CLASS_NAMES_MULTI = ["No depression", "Mild", "Moderate", "Severe"]
CLASS_NAMES_BINARY = ["Not depressed", "Depressed"]

# experimental settings: (task, feature set)
SETTINGS = [
    ("binary", "BIO"),
    ("binary", "ALL"),
    ("multi", "BIO"),
    ("multi", "ALL"),
]


def setting_key(task: str, fset: str) -> str:
    """Name used for the result files, e.g. 'nhanes-binary-ALL'."""
    return f"nhanes-{task}-{fset}"
