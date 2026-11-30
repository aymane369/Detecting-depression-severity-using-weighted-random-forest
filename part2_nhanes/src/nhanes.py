"""NHANES 2009-2018 dataset: PHQ-9 depression score + routine blood markers + clinical history.

Built from the public CDC files in ``data/raw`` (fetched by ``scripts/00_download_and_build.py``). Every participant belongs to
exactly one 2-year cycle and has a unique SEQN, so there are no repeated visits. There is **no imputation**: a row is
kept only if the PHQ-9 and every selected variable are observed (complete-case analysis).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

CYCLES = {"F": "2009-2010", "G": "2011-2012", "H": "2013-2014", "I": "2015-2016", "J": "2017-2018"}
RAW_DIR = C.RAW_DIR
PROCESSED = C.DATA_PATH
ADULT_AGE = 18

# routine blood markers linked to inflammation / oxidative stress / metabolism (NHANES column -> short name)
LAB_COLUMNS = {
    "LBXSAL": "albumin", "LBXSTB": "bilirubin", "LBXSUA": "uric_acid", "LBXSGTSI": "ggt", "LBXSATSI": "alt",
    "LBXSASSI": "ast", "LBXSAPSI": "alp", "LBXSLDSI": "ldh", "LBXSCR": "creatinine", "LBXSCH": "cholesterol",
    "LBXWBCSI": "wbc", "LBXNEPCT": "neutrophil_pct", "LBXLYPCT": "lymphocyte_pct", "LBXPLTSI": "platelets",
    "LBXHGB": "hemoglobin", "LBXGH": "hba1c",
}
PHQ_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]


def _read(name: str, suffix: str) -> pd.DataFrame:
    return pd.read_sas(RAW_DIR / f"{name}_{suffix}.xpt", format="xport", encoding="utf-8")


def _yes_no(s: pd.Series) -> pd.Series:
    """NHANES coding 1 = yes, 2 = no; 7 (refused), 9 (don't know) and missing -> NaN."""
    return s.map({1.0: 1.0, 2.0: 0.0})


def _one_cycle(suffix: str) -> pd.DataFrame:
    demo = _read("DEMO", suffix)[["SEQN", "RIDAGEYR", "RIAGENDR"]]
    dpq = _read("DPQ", suffix)[["SEQN"] + PHQ_ITEMS]
    labs = _read("BIOPRO", suffix).merge(_read("CBC", suffix), on="SEQN").merge(_read("GHB", suffix), on="SEQN")
    labs = labs[["SEQN"] + list(LAB_COLUMNS)]
    diq = _read("DIQ", suffix)[["SEQN", "DIQ010", "DIQ050", "DIQ070"]]
    bpq = _read("BPQ", suffix)[["SEQN", "BPQ020", "BPQ040A"]]
    mcq = _read("MCQ", suffix)[["SEQN"] + [f"MCQ160{x}" for x in "BCDEF"]]
    df = demo.merge(dpq, on="SEQN").merge(labs, on="SEQN").merge(diq, on="SEQN").merge(bpq, on="SEQN").merge(mcq, on="SEQN")
    df["cycle"] = CYCLES[suffix]
    return df


def merged_frame() -> pd.DataFrame:
    """All adults who have a PHQ-9 questionnaire, the lab panels and the history questionnaires (before any NaN filter)."""
    df = pd.concat([_one_cycle(s) for s in CYCLES], ignore_index=True)
    return df[df["RIDAGEYR"] >= ADULT_AGE].reset_index(drop=True)


def build(verbose: bool = True) -> pd.DataFrame:
    """Create the analysis table and save it to ``data/nhanes_phq9.csv``."""
    df = merged_frame()
    log = [("adults with PHQ-9 + lab panels + history files", len(df))]

    # PHQ-9: every item must be answered 0-3 (7 = refused, 9 = don't know). Zeros are stored as ~5e-79 in the XPT files.
    items = df[PHQ_ITEMS].where(df[PHQ_ITEMS] <= 3).round()
    df = df.loc[items.notna().all(axis=1)].copy()
    df["PHQ-9-Score"] = items.loc[df.index].sum(axis=1).astype(int)
    log.append(("all 9 PHQ-9 items valid", len(df)))

    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int), "cycle": df["cycle"], "PHQ-9-Score": df["PHQ-9-Score"]})
    out["age"] = df["RIDAGEYR"]
    out["sex_male"] = (df["RIAGENDR"] == 1).astype(int)
    out["diabetes"] = _yes_no(df["DIQ010"].replace(3.0, 2.0))             # 'borderline' counted as no
    on_dm_drug = (df["DIQ050"] == 1) | (df["DIQ070"] == 1)
    out["diabetes_med"] = np.where(out["diabetes"] == 1, on_dm_drug.astype(float), 0.0)
    out["diabetes_med"] = out["diabetes_med"].where(out["diabetes"].notna())
    out["hypertension"] = _yes_no(df["BPQ020"])
    out["ht_med"] = np.where(out["hypertension"] == 1, (df["BPQ040A"] == 1).astype(float), 0.0)
    out["ht_med"] = pd.Series(out["ht_med"], index=out.index).where(out["hypertension"].notna())
    cvd = df[[f"MCQ160{x}" for x in "BCDEF"]].apply(_yes_no)               # heart failure, CHD, angina, heart attack, stroke
    out["cvd"] = np.where((cvd == 1).any(axis=1), 1.0, np.where((cvd == 0).all(axis=1), 0.0, np.nan))
    for col, name in LAB_COLUMNS.items():
        out[name] = df[col]
    out["nlr"] = out["neutrophil_pct"] / out["lymphocyte_pct"]            # neutrophil-to-lymphocyte ratio

    features = C.BIOMARKERS + C.CLINICAL
    log.append(("(before complete-case filter)", len(out)))
    out = out.dropna(subset=features).reset_index(drop=True)
    log.append(("complete cases on every selected variable", len(out)))
    for c in C.CLINICAL:
        if c != "age":
            out[c] = out[c].astype(int)
    out.to_csv(PROCESSED, index=False)
    if verbose:
        for step, n in log:
            print(f"{step:55s} {n:>7,d}")
    return out


def load_processed() -> pd.DataFrame:
    if not PROCESSED.exists():
        raise FileNotFoundError(f"{PROCESSED} not found: run `python scripts/00_download_and_build.py` first.")
    return pd.read_csv(PROCESSED)


if __name__ == "__main__":
    build()
