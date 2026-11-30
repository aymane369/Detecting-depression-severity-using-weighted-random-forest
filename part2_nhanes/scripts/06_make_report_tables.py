"""Step 6 - generate the LaTeX tables of the (French) report from the result CSV files.

Every number printed in the report tables comes from results/*.csv or from the dataset; nothing is typed by hand.
Output: report/tables/*.tex  (included with \\input in report/rapport_nhanes.tex)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config as C
from src import data as D
from src import models as M

R = C.RESULTS_DIR
T = C.TABLE_DIR
T.mkdir(parents=True, exist_ok=True)

BIN_ALL, MULTI_ALL = C.setting_key("binary", "ALL"), C.setting_key("multi", "ALL")
BIN_BIO, MULTI_BIO = C.setting_key("binary", "BIO"), C.setting_key("multi", "BIO")
ORDER = [BIN_ALL, MULTI_ALL, BIN_BIO, MULTI_BIO]
SET_SHORT = {BIN_ALL: "Binaire, toutes var.", MULTI_ALL: "4 classes, toutes var.",
             BIN_BIO: "Binaire, sang seul", MULTI_BIO: "4 classes, sang seul"}


# ------------------------------------------------------------------------------ formatting helpers
def f3(x, bold=False) -> str:
    if pd.isna(x):
        return "--"
    s = f"{x:.3f}".replace(".", ",")
    return f"\\textbf{{{s}}}" if bold else s


def fp(p) -> str:
    """p-value in French typography."""
    if pd.isna(p):
        return "--"
    if p < 0.001:
        return "$<\\!10^{-3}$"
    return f"{p:.3f}".replace(".", ",")


def fg(x) -> str:
    """signed gain."""
    if pd.isna(x):
        return "--"
    return f"{x:+.3f}".replace(".", ",").replace("-", "$-$")


def fd(x, nd=1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def write(name: str, body: str) -> None:
    (T / f"{name}.tex").write_text(body, encoding="utf-8")


def tabular(colspec: str, header: list[str], rows: list[list[str]], midrules: list[int] | None = None) -> str:
    out = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
    # a header line that already ends with a row break or a rule must not get another row break
    ends_ok = re.compile(r"(\\\\|\\midrule|\\cmidrule(\([a-z]*\))?\{[\d-]+\})\s*$")
    out += [h if ends_ok.search(h) else h + " \\\\" for h in header]
    out.append("\\midrule")
    for i, r in enumerate(rows):
        out.append(" & ".join(r) + " \\\\")
        if midrules and i in midrules:
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out)


def best_method(hold: pd.DataFrame, key: str, model: str) -> str:
    sub = hold[(hold.setting == key) & (hold.model == model) & (hold.method != "default")]
    return sub.sort_values("cv_auc", ascending=False).iloc[0]["method"]


# ------------------------------------------------------------------------------ tables
# NHANES variable descriptions: (name, unit / coding, NHANES file and column)
VARIABLES = [
    ("albumin", "g/dL", "BIOPRO LBXSAL"), ("bilirubin", "mg/dL", "BIOPRO LBXSTB"),
    ("uric_acid", "mg/dL", "BIOPRO LBXSUA"), ("ggt", "U/L", "BIOPRO LBXSGTSI"), ("alt", "U/L", "BIOPRO LBXSATSI"),
    ("ast", "U/L", "BIOPRO LBXSASSI"), ("alp", "U/L", "BIOPRO LBXSAPSI"), ("ldh", "U/L", "BIOPRO LBXSLDSI"),
    ("creatinine", "mg/dL", "BIOPRO LBXSCR"), ("cholesterol", "mg/dL", "BIOPRO LBXSCH"),
    ("wbc", "$10^3$/\\textmu L", "CBC LBXWBCSI"), ("neutrophil_pct", "\\%", "CBC LBXNEPCT"),
    ("lymphocyte_pct", "\\%", "CBC LBXLYPCT"), ("nlr", "", "calculé"), ("platelets", "$10^3$/\\textmu L", "CBC LBXPLTSI"),
    ("hemoglobin", "g/dL", "CBC LBXHGB"), ("hba1c", "\\%", "GHB LBXGH"),
    ("age", "années", "DEMO RIDAGEYR"), ("sex_male", "\\% d'hommes", "DEMO RIAGENDR"), ("diabetes", "\\% oui", "DIQ DIQ010"),
    ("diabetes_med", "\\% oui", "DIQ DIQ050/070"), ("hypertension", "\\% oui", "BPQ BPQ020"),
    ("ht_med", "\\% oui", "BPQ BPQ040A"), ("cvd", "\\% oui", "MCQ MCQ160B--F"),
]


def tab_variables() -> None:
    """Description of the 24 predictors on the experimental sample (mean and SD, or percentage)."""
    df = D.load_dataset()
    rows = []
    for name, unit, code in VARIABLES:
        x = df[name]
        if set(x.unique()) <= {0, 1}:   # binary variable: percentage of 1s, no unit
            label, stat = C.FEATURE_FR[name], f"{fd(100 * x.mean())}\\,\\%"
        else:
            nd = 2 if x.mean() < 10 else 1
            label = C.FEATURE_FR[name] + (f" ({unit})" if unit else "")
            stat = f"{fd(x.mean(), nd)} ({fd(x.std(), nd)})"
        rows.append([label, f"\\scriptsize {code}", stat])
    n_blood = len(C.BIOMARKERS)
    header = ["Variable (unité) & Fichier CDC & Moyenne (ET)"]
    write("tab_variables", tabular("lll", header, rows, midrules=[n_blood - 1]))


def tab_baseline(hold: pd.DataFrame) -> None:
    """Baseline (default hyper-parameters) of the six article models, all features (article Tables 5 and 9)."""
    rows = []
    for m in M.BASE_MODELS:
        r = []
        for key in (BIN_ALL, MULTI_ALL):
            s = hold[(hold.setting == key) & (hold.method == "default") & hold.model.isin(M.BASE_MODELS)]
            x = s[s.model == m].iloc[0]
            r += [f3(x.accuracy, x.accuracy == s.accuracy.max()), f3(x.f1, x.f1 == s.f1.max()),
                  f3(x.f1_macro, x.f1_macro == s.f1_macro.max()), f3(x.auc, x.auc == s.auc.max()),
                  f3(x.auc_pr, x.auc_pr == s.auc_pr.max())]
        rows.append([m] + r)
    header = ["& \\multicolumn{5}{c}{Binaire} & \\multicolumn{5}{c}{4 classes} \\\\ \\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
              "Modèle & Acc. & F1$_p$ & F1$_m$ & AUC & AUC-PR & Acc. & F1$_p$ & F1$_m$ & AUC & AUC-PR"]
    write("tab_baseline", tabular("l" + "c" * 10, header, rows))


def tab_before_after(hold: pd.DataFrame) -> None:
    rows = []
    for m in M.MODEL_NAMES:
        r = [m]
        for key in ORDER:
            vals = [hold[(hold.setting == key) & (hold.model == m) & (hold.method == meth)].auc.iloc[0]
                    for meth in ("default", "grid", "random")]
            r += [f3(v, v == max(vals) and max(vals) > vals[0]) for v in vals]
        rows.append(r)
    header = ["& \\multicolumn{3}{c}{Binaire, toutes var.} & \\multicolumn{3}{c}{4 classes, toutes var.} & "
              "\\multicolumn{3}{c}{Binaire, sang seul} & \\multicolumn{3}{c}{4 classes, sang seul} \\\\"
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}",
              "Modèle & Déf. & Grid & Rand. & Déf. & Grid & Rand. & Déf. & Grid & Rand. & Déf. & Grid & Rand."]
    write("tab_before_after", tabular("l" + "ccc" * 4, header, rows, midrules=[5]))


def tab_weighted(hold: pd.DataFrame) -> None:
    """Weighted models (article Table 13 analogue): default vs tuned (method chosen by CV score), 4 classes."""
    key = MULTI_ALL
    rows = []
    for m in ["RF", "WLR", "WRF", "RF-SMOTE", "WHGB"]:
        for meth in ("default", best_method(hold, key, m)):
            x = hold[(hold.setting == key) & (hold.model == m) & (hold.method == meth)].iloc[0]
            lab = f"{m}" + ("" if meth == "default" else f" ({meth})")
            rows.append([lab, f3(x.accuracy), f3(x.f1), f3(x.f1_macro), f3(x.balanced_acc), f3(x.auc), f3(x.auc_pr)])
    wo = hold[(hold.setting == key) & (hold.model == "WRF") & (hold.method == "optuna")]
    if len(wo):
        x = wo.iloc[0]
        rows.append(["WRF (optuna)", f3(x.accuracy), f3(x.f1), f3(x.f1_macro), f3(x.balanced_acc), f3(x.auc), f3(x.auc_pr)])
    header = [f"\\multicolumn{{7}}{{l}}{{\\textit{{{SET_SHORT[key]}}}}} \\\\ \\midrule",
              "Modèle & Acc. & F1$_p$ & F1$_m$ & Acc.$_{éq}$ & AUC & AUC-PR"]
    write("tab_weighted", tabular("lcccccc", header, rows))


def tab_time(hold: pd.DataFrame) -> None:
    key = BIN_ALL
    rows = []
    for m in M.MODEL_NAMES:
        s = hold[(hold.setting == key) & (hold.model == m)]
        g = s[s.method == "grid"].iloc[0]
        r_ = s[s.method == "random"].iloc[0]
        d = s[s.method == "default"].iloc[0]
        rows.append([m, f"{d.time_s:.2f}".replace(".", ","), f"{int(g.n_fits)}", f"{g.time_s:.0f}",
                     f"{int(r_.n_fits)}", f"{r_.time_s:.0f}", f3(d.cv_auc), f3(g.cv_auc), f3(r_.cv_auc)])
    wo = hold[(hold.setting == key) & (hold.model == "WRF") & (hold.method == "optuna")]
    header = ["Modèle & Déf. & \\multicolumn{2}{c}{Grid} & \\multicolumn{2}{c}{Random} & \\multicolumn{3}{c}{AUC-VC} \\\\"
              "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}",
              " & (s) & fits & s & fits & s & Déf. & Grid & Rand."]
    body = tabular("lcrrrrccc", header, rows)
    if len(wo):
        body += f"\n\n\\smallskip\\noindent\\footnotesize Optuna (TPE, WRF) : {int(wo.iloc[0].n_fits)} fits, {wo.iloc[0].time_s:.0f}\\,s."
    write("tab_time", body)


def tab_gain() -> None:
    g = pd.read_csv(R / "stats_tuning_gain.csv")
    g = g[g.metric == "auc"]
    rows = []
    for m in M.MODEL_NAMES:
        r = [m]
        for key in ORDER:
            x = g[(g.setting == key) & (g.model == m)].iloc[0]
            r += [f3(x.mean_default), fg(x.gain), fp(x.p_wilcoxon_holm), fp(x.p_ttest_corrected)]
        rows.append(r)
    header = ["& \\multicolumn{4}{c}{Binaire, toutes var.} & \\multicolumn{4}{c}{4 classes, toutes var.} & "
              "\\multicolumn{4}{c}{Binaire, sang seul} & \\multicolumn{4}{c}{4 classes, sang seul} \\\\"
              "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\\cmidrule(lr){14-17}",
              "Modèle & AUC$_0$ & $\\Delta$ & $p_W$ & $p_{NB}$ & AUC$_0$ & $\\Delta$ & $p_W$ & $p_{NB}$ & "
              "AUC$_0$ & $\\Delta$ & $p_W$ & $p_{NB}$ & AUC$_0$ & $\\Delta$ & $p_W$ & $p_{NB}$"]
    write("tab_gain", tabular("l" + "cccc" * 4, header, rows, midrules=[5]))


def tab_friedman() -> None:
    """One table: Friedman + Conover-Holm for the 6 base classifiers (RF vs others) and for the weighted models."""
    f = pd.read_csv(R / "stats_friedman.csv")
    rows = []
    for key in ORDER:
        for variant, vlab in (("default", "défaut"), ("tuned", "optimisé")):
            r = [SET_SHORT[key] if variant == "default" else "", vlab]
            g = f[(f.setting == key) & (f.variant == variant) & (f.group == "base6")]
            top = g[g.other == "(all)"].iloc[0]
            post = g[g.other != "(all)"].set_index("other")["p_conover"]
            r += [f"{top.chi2:.1f}".replace(".", ","), fp(top.p_friedman)] + [fp(post[m]) for m in ["LR", "KNN", "SVM", "NB", "ANN"]]
            w = f[(f.setting == key) & (f.variant == variant) & (f.group == "weighted")]
            wt = w[w.other == "(all)"].iloc[0]
            wp = w[w.other != "(all)"].set_index("other")["p_conover"]
            r += [f"{wt.chi2:.1f}".replace(".", ","), fp(wt.p_friedman), fp(wp["WLR"]), fp(wp["RF-SMOTE"])]
            rows.append(r)
    header = [r"& & \multicolumn{7}{c}{Six classifieurs de base (RF contre\,\dots)} & "
              r"\multicolumn{4}{c}{Modèles pondérés (WRF contre\,\dots)} \\"
              r"\cmidrule(lr){3-9}\cmidrule(lr){10-13}",
              r"Cadre & Variante & $\chi^2$ & $p_F$ & LR & KNN & SVM & NB & ANN & $\chi^2$ & $p_F$ & WLR & RF-SMOTE"]
    write("tab_friedman", tabular("llccccccccccc", header, rows, midrules=[1, 3, 5]))


def tab_bootstrap() -> None:
    b = pd.read_csv(R / "holdout_bootstrap_ci.csv")
    rows = []
    for key in ORDER:
        r = [SET_SHORT[key]]
        for m in ("RF", "WRF"):
            s = b[(b.setting == key) & (b.model == m)]
            for _, x in s.iterrows():
                r.append(f"{f3(x.auc)} [{f3(x.ci_low)} ; {f3(x.ci_high)}]")
        rows.append(r)
    header = ["Cadre & RF défaut & RF optimisé & WRF défaut & WRF optimisé"]
    write("tab_bootstrap", tabular("lcccc", header, rows))


def tab_grids() -> None:
    def fmt_vals(v) -> str:
        s = ", ".join("None" if x is None else (f"{x:g}" if isinstance(x, float) else str(x)) for x in v)
        return "\\{" + s.replace("_", "\\_") + "\\}"

    def fmt_dist(v) -> str:
        if isinstance(v, list):
            return fmt_vals(v)
        a = getattr(v, "args", None)
        name = type(getattr(v, "dist", v)).__name__
        if hasattr(v, "dist"):
            name = v.dist.name
            a = v.args
        return f"{name}({', '.join(f'{x:g}' for x in a)})"

    rows = []
    for m in M.MODEL_NAMES:
        g = M.GRIDS[m]
        sub = g[0] if isinstance(g, list) else g
        grid = "; ".join(f"{k.split('__')[1].replace('_', chr(92) + '_')}={fmt_vals(v)}" for k, v in sub.items())
        d = M.DISTRIBUTIONS[m]
        dist = "; ".join(f"{k.split('__')[1].replace('_', chr(92) + '_')}={fmt_dist(v)}" for k, v in d.items())
        rows.append([m, str(M.grid_size(m)), f"\\scriptsize {grid}", f"\\scriptsize {dist}"])
    write("tab_grids", tabular("lrp{6.4cm}p{6.4cm}", ["Modèle & $|\\mathcal G|$ & Grille (GridSearchCV) & Distributions (RandomizedSearchCV)"], rows))


def tab_importance(top: int = 10) -> None:
    p = pd.read_csv(R / "permutation_importance.csv")
    keys = [BIN_ALL, MULTI_ALL, BIN_BIO]
    order = p[p.setting == BIN_ALL].sort_values("importance_mean", ascending=False).feature.head(top)
    rows = []
    for f in order:
        r = [C.FEATURE_FR[f]]
        for key in keys:
            x = p[(p.setting == key) & (p.feature == f)]
            r.append("--" if x.empty else f"{f3(x.iloc[0].importance_mean)} $\\pm$ {f3(x.iloc[0].importance_std)}")
        rows.append(r)
    write("tab_importance", tabular("lccc", ["Variable & Binaire, toutes var. & 4 cl., toutes var. & Binaire, sang seul"], rows))


def tab_featureset() -> None:
    f = pd.read_csv(R / "stats_featureset.csv")
    rows = [[f"{'Binaire' if r.task == 'binary' else '4 classes'}",
             f3(r.mean_biomarkers_only), f3(r.mean_ALL), fg(r.gain), fp(r.p_wilcoxon), fp(r.p_ttest_corrected)]
            for r in f.itertuples()]
    write("tab_featureset", tabular("lccccc", ["Tâche & AUC sang seul & AUC toutes var. & $\\Delta$ & $p_W$ & $p_{NB}$"], rows))


def main() -> None:
    hold = pd.read_csv(R / "holdout_all_metrics.csv")
    tab_variables()
    tab_grids()
    tab_baseline(hold)
    tab_before_after(hold)
    tab_weighted(hold)
    tab_time(hold)
    if (R / "holdout_bootstrap_ci.csv").exists():
        tab_bootstrap()
    if (R / "stats_tuning_gain.csv").exists():
        tab_gain()
        tab_friedman()
        tab_featureset()
    if (R / "permutation_importance.csv").exists():
        tab_importance()
    print("tables written to", T)


if __name__ == "__main__":
    main()
