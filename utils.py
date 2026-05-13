import os
from pathlib import Path

import numpy as np
import pandas as pd


def p(path):
    return Path(os.path.expanduser(str(path))).resolve()


def add_day(df, col="date"):
    df[col] = pd.to_datetime(df[col], errors="coerce")
    df = df.dropna(subset=[col]).copy()
    df["day"] = df[col].dt.floor("D")
    return df


def safe_auc(metric_func, y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return metric_func(y_true, y_score)
    except Exception:
        return None
