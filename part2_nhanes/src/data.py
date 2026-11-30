"""Data loading, target construction and the stratified sample used by the experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from . import nhanes


def load_dataset() -> pd.DataFrame:
    """NHANES 2009-2018 adults (see src/nhanes.py) with both targets, stratified-subsampled to C.N_SAMPLE rows."""
    df = nhanes.load_processed()
    n = C.N_SAMPLE
    if n is not None and n < len(df):
        y4 = pd.cut(df[C.TARGET_COL], C.PHQ_BINS, labels=False)
        df, _ = train_test_split(df, train_size=n, stratify=y4, random_state=C.SEED)
    df = df.reset_index(drop=True)
    df["y_binary"] = (df[C.TARGET_COL] > 4).astype(int)
    df["y_multi"] = pd.cut(df[C.TARGET_COL], C.PHQ_BINS, labels=False).astype(int)
    return df


def get_xy(task: str, fset: str) -> tuple[pd.DataFrame, np.ndarray]:
    df = load_dataset()
    y = df["y_binary" if task == "binary" else "y_multi"].to_numpy()
    return df[C.FEATURE_SETS[fset]].copy(), y


def holdout_split(X: pd.DataFrame, y: np.ndarray, seed: int = C.SEED):
    """70/30 split stratified on the 4-class target, so that the binary and multiclass experiments share the same split."""
    strat = load_dataset()["y_multi"]
    return train_test_split(X, y, test_size=C.TEST_SIZE, stratify=strat, random_state=seed)


def class_names(task: str) -> list[str]:
    return C.CLASS_NAMES_BINARY if task == "binary" else C.CLASS_NAMES_MULTI
