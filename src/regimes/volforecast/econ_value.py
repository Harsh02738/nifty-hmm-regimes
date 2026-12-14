"""Economic value of volatility timing (Fleming, Kirby & Ostdiek 2001, 2003)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .. import strategy

ANN = 252


def vol_timed_signal(fvar: pd.Series, target_vol: float = 0.12, cap: float = 1.0,
                     band: float = 0.1) -> pd.Series:
    """Position = target / forecast annualised vol, capped; decided at close of t."""
    ann_vol = np.sqrt(fvar * ANN)
    return strategy.hysteresis((target_vol / ann_vol).clip(0, cap), band)


def performance_fee(r_dyn: pd.Series, r_static: pd.Series, gamma: float = 5.0) -> float:
    """Annualised fee (in return units) a quadratic-utility investor would pay to switch from the
    static strategy to the dynamic one: solve U(R_dyn - fee) = U(R_static), mean daily utility."""
    r_dyn, r_static = r_dyn.align(r_static, join="inner")
    c = gamma / (2 * (1 + gamma))
    u = lambda R: (R - c * R**2).mean()  # noqa: E731  (R is the gross return)
    target = u(1 + r_static)
    f = lambda fee: u(1 + r_dyn - fee) - target  # noqa: E731
    try:
        daily = brentq(f, -0.01, 0.01)
    except ValueError:
        return float("nan")
    return float(daily * ANN)
