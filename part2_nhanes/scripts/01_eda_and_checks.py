"""Step 1 - dataset description, sanity checks and leakage checks.

Description : one row per person, class balance and correlations with the PHQ-9 score of the experimental sample
              (figures eda_distribution and eda_correlation).
Checks      : default random-forest AUC under (i) random 5-fold CV, (ii) shuffled labels (must be ~0.5),
              (iii) leave-one-cycle-out (train on four survey cycles, test on the fifth).
Outputs     : results/nhanes_checks.json, figures/eda_distribution.*, figures/eda_correlation.*
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src import config as C
from src import data as D
from src import models as M
from src import nhanes as N
from src import plotting as P

P.set_style()


def fit_auc(Xtr, ytr, Xte, yte):
    est = M.build("RF").fit(Xtr, ytr)
    return roc_auc_score(yte, est.predict_proba(Xte)[:, 1])


def fig_distribution(sample: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axes[0]
    ax.hist(sample[C.TARGET_COL], bins=np.arange(-0.5, 28.5, 1), color=P.BLUE, edgecolor="white", lw=0.4)
    for t in (4.5, 13.5, 20.5):
        ax.axvline(t, color=P.RED, lw=0.9, ls="--")
    ax.set(xlabel="Score PHQ-9", ylabel="Effectif", title="(a) Distribution du score PHQ-9")
    ax = axes[1]
    counts = sample["y_multi"].value_counts().sort_index()
    ax.bar(P.CLASS_FR_MULTI, counts.values, color=P.SEVERITY_COLORS)
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{100 * v / counts.sum():.1f} %", ha="center", va="bottom", fontsize=7)
    ax.set(ylabel="Effectif", title="(b) Quatre classes de sévérité")
    fig.tight_layout()
    P.save(fig, "eda_distribution")


def fig_correlation(sample: pd.DataFrame) -> None:
    feats = C.BIOMARKERS + C.CLINICAL
    corr = sample[feats + [C.TARGET_COL]].corr()[C.TARGET_COL].drop(C.TARGET_COL).sort_values()
    fig, ax = plt.subplots(figsize=(3.4, 4.2))
    ax.barh([C.FEATURE_FR[f] for f in corr.index], corr.values,
            color=[P.ORANGE if f in C.BIOMARKERS else P.BLUE for f in corr.index])
    ax.axvline(0, color="k", lw=0.6)
    ax.set(xlabel="Corrélation de Pearson avec le PHQ-9")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    P.save(fig, "eda_correlation")


def main() -> None:
    full = N.load_processed()
    sample = D.load_dataset()
    out = {
        "n_full": len(full), "n_sample": len(sample), "unique_seqn": int(full.SEQN.nunique()),
        "n_by_cycle": full.cycle.value_counts().sort_index().to_dict(),
        "class_counts_sample": sample["y_multi"].value_counts().sort_index().to_dict(),
        "prevalence_depressed_sample": float(sample["y_binary"].mean()),
        "corr_with_phq9": sample[C.BIOMARKERS + C.CLINICAL + [C.TARGET_COL]].corr()[C.TARGET_COL]
        .drop(C.TARGET_COL).round(3).to_dict(),
    }
    fig_distribution(sample)
    fig_correlation(sample)

    res = {}
    for fset, cols in C.FEATURE_SETS.items():
        X, y = sample[cols], sample["y_binary"].to_numpy()
        jobs = []
        for r in range(3):  # 3 repeats x 5 folds
            skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED + r)
            yperm = np.random.default_rng(C.SEED + r).permutation(y)
            for tr, te in skf.split(X, y):
                jobs.append(("random", delayed(fit_auc)(X.iloc[tr], y[tr], X.iloc[te], y[te])))
                jobs.append(("shuffled", delayed(fit_auc)(X.iloc[tr], yperm[tr], X.iloc[te], yperm[te])))
        for cyc in sorted(sample.cycle.unique()):
            te = (sample.cycle == cyc).to_numpy()
            jobs.append(("leave_one_cycle_out", delayed(fit_auc)(X[~te], y[~te], X[te], y[te])))
        vals = Parallel(n_jobs=-1)(j for _, j in jobs)
        df = pd.DataFrame({"protocol": [k for k, _ in jobs], "auc": vals})
        res[fset] = df.groupby("protocol")["auc"].agg(["mean", "std"]).round(4).to_dict("index")
    out["rf_default_auc"] = res
    C.RESULTS_DIR.mkdir(exist_ok=True)
    (C.RESULTS_DIR / "nhanes_checks.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
