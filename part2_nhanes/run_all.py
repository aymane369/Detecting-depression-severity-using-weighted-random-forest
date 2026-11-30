"""Run the whole NHANES pipeline end to end (about 10 h on a 12-thread CPU, of which ~7.5 h is the nested CV).

    python run_all.py            # all steps
    python run_all.py --from 3   # resume from step 3

Steps: 1 download + build the data | 2 EDA + validity checks | 3 hold-out experiments | 4 nested CV |
       5 statistical tests | 6 diagnostics + figures | 7 LaTeX tables | 8 compile the French report (needs pdflatex)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("Download the CDC files and build the analysis table", ["scripts/00_download_and_build.py"]),
    ("EDA and validity checks", ["scripts/01_eda_and_checks.py"]),
    ("Hold-out experiments (default / grid / random / optuna)", ["scripts/02_holdout_experiments.py"]),
    ("Nested cross-validation", ["scripts/03_nested_cv.py"]),
    ("Statistical tests", ["scripts/04_statistical_tests.py"]),
    ("Diagnostics and figures", ["scripts/05_diagnostics_and_figures.py"]),
    ("LaTeX tables", ["scripts/06_make_report_tables.py"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1, help=f"first step to run (1-{len(STEPS) + 1})")
    args = ap.parse_args()
    for i, (title, cmd) in enumerate(STEPS, start=1):
        if i < args.start:
            continue
        print(f"\n##### Step {i}: {title}", flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
    if args.start <= len(STEPS) + 1 and shutil.which("pdflatex"):
        print(f"\n##### Step {len(STEPS) + 1}: compile report", flush=True)
        for _ in range(2):  # twice for cross-references
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "rapport.tex"], cwd=ROOT / "report", check=True,
                           stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
