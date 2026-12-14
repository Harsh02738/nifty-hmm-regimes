"""Strictly causal features: every value at row t uses data up to and including t."""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252
FEATURE_SETS = {
    # column order matters: 0 = return, then volatility-type columns
    "base": ["ret", "rv10", "logvix", "dlogvix5"],
    "no_vix": ["ret", "rv10", "rv21"],
    "vix_rv": ["ret", "rv10", "logvix", "dlogvix5", "vrp"],
    # direction-aware: adds momentum and distance from the 200-day average
    "trend": ["ret", "rv10", "logvix", "dlogvix5", "mom21", "mom63", "dist200"],
}
_LEGACY = ["ret", "rv10", "rv21", "logvix", "dlogvix5", "vrp"]
VOL_COLS = {"rv10", "rv21", "logvix"}


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["ret"] = np.log(df["nifty"]).diff()
    out["rv10"] = out["ret"].rolling(10).std() * np.sqrt(ANN)
    out["rv21"] = out["ret"].rolling(21).std() * np.sqrt(ANN)
    out["logvix"] = np.log(df["vix"])
    out["dlogvix5"] = out["logvix"].diff(5)
    out["vrp"] = df["vix"] / 100 - out["rv21"]  # variance-risk-premium proxy
    lp = np.log(df["nifty"])
    out["mom21"] = lp.diff(21)
    out["mom63"] = lp.diff(63)
    out["dist200"] = lp - np.log(df["nifty"].rolling(200).mean())
    # keep the original row index so earlier results are unchanged; the trend columns
    # are NaN for the first ~200 rows and are dropped only when that feature set is selected
    return out.dropna(subset=_LEGACY)


def select(feat: pd.DataFrame, name: str = "base") -> pd.DataFrame:
    return feat[FEATURE_SETS[name]].dropna()
