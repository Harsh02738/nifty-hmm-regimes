"""Realized-variance proxies from daily OHLC (no intraday data available)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FLOOR = 1e-8  # daily variance floor (about 0.2% daily vol) to keep QLIKE finite


def garman_klass(o, h, l, c) -> pd.Series:
    """Garman-Klass (1980) open-to-close range variance, unbiased for driftless Brownian motion."""
    hl = np.log(h / l)
    co = np.log(c / o)
    return 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2


def proxy_gk_overnight(df: pd.DataFrame) -> pd.Series:
    """Primary target: GK intraday variance + squared overnight gap = full close-to-close variance
    with lower noise than r^2. Rows with unusable OHLC fall back to r^2."""
    gk = garman_klass(df["n_open"], df["n_high"], df["n_low"], df["nifty"])
    gap = np.log(df["n_open"] / df["nifty"].shift(1)) ** 2
    rv = gk + gap
    r2 = np.log(df["nifty"]).diff() ** 2
    rv = rv.where(rv > 0, r2)
    return rv.clip(lower=FLOOR).where(df["nifty"].shift(1).notna())


def proxy_sq_return(df: pd.DataFrame) -> pd.Series:
    return (np.log(df["nifty"]).diff() ** 2).clip(lower=FLOOR)


def forward_average(rv: pd.Series, h: int) -> pd.Series:
    """Target at origin t: mean of daily variance over t+1..t+h (NaN where not yet observed)."""
    return rv.rolling(h).mean().shift(-h)
