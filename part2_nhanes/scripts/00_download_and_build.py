"""Step 0 - download the public NHANES 2009-2018 files from the CDC and build the analysis table.

40 small SAS-transport files (about 91 MB in total): for each 2-year cycle DEMO (demographics), DPQ (PHQ-9),
BIOPRO (blood biochemistry), CBC (blood count), GHB (HbA1c), DIQ (diabetes), BPQ (blood pressure), MCQ (heart disease).
Files already present in data/raw are skipped. The analysis table data/nhanes_phq9.csv is then (re)built:
one row per adult with a complete PHQ-9 and complete selected variables, no imputation.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import nhanes as N

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
FILES = ["DEMO", "DPQ", "BIOPRO", "CBC", "GHB", "DIQ", "BPQ", "MCQ"]
START_YEAR = {"F": 2009, "G": 2011, "H": 2013, "I": 2015, "J": 2017}   # folder = first year of the cycle


def download() -> None:
    N.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, year in START_YEAR.items():
        for name in FILES:
            target = N.RAW_DIR / f"{name}_{suffix}.xpt"
            if target.exists() and target.stat().st_size > 0:
                continue
            url = f"{BASE}/{year}/DataFiles/{name}_{suffix}.xpt"
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, target)
    print("raw files:", len(list(N.RAW_DIR.glob("*.xpt"))), "in", N.RAW_DIR)


def main() -> None:
    download()
    N.build()


if __name__ == "__main__":
    main()
