"""Regime probabilities -> positions -> net returns.

Timing convention: a position decided with information at the close of day t earns the
return of day t+1 (one-day execution lag). Costs are charged on |change in held position|.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def target_position(p: pd.DataFrame, kind: str = "A", lam: float = 0.5,
                    target_vol: float = 0.12, cap: float = 1.0) -> pd.Series:
    if kind == "A":      # long only when bull is the most probable regime
        return (p["p_bull"] > p[["p_bear", "p_hv"]].max(axis=1)).astype(float)
    if kind in ("B", "C"):  # probability-scaled, penalise high-vol probability
        return (p["p_bull"] - lam * p["p_hv"]).clip(0, 1)
    if kind == "D":      # risk sizing: scale to a fixed vol target using HMM-expected vol
        return (target_vol / p["exp_vol"]).clip(0, cap)
    raise ValueError(kind)


def hysteresis(target: pd.Series, band: float = 0.1) -> pd.Series:
    """Only trade when the target moves more than `band` away from the held position."""
    pos = np.empty(len(target))
    cur = 0.0
    for i, t in enumerate(target.to_numpy()):
        if abs(t - cur) > band or t in (0.0, 1.0) and t != cur and abs(t - cur) > band / 2:
            cur = t
        pos[i] = cur
    return pd.Series(pos, index=target.index)


def vol_target(pos: pd.Series, ret: pd.Series, target_vol: float = 0.11,
               window: int = 21) -> pd.Series:
    rv = ret.rolling(window).std() * np.sqrt(ANN)  # causal: uses returns up to t
    scale = (target_vol / rv).clip(upper=1.0).reindex(pos.index).fillna(1.0)
    return pos * scale


def run(ret: pd.Series, signal: pd.Series, cost_bps: float = 10.0,
        cash_rate: float = 0.0, lev_spread: float = 0.01) -> pd.DataFrame:
    """ret: simple daily index returns. signal: position decided at close of each day."""
    ret = ret.reindex(signal.index)
    held = signal.shift(1).fillna(0.0)
    cash = cash_rate / ANN
    gross = held * ret + (1 - held) * cash
    cost = cost_bps / 1e4 * held.diff().abs().fillna(held.abs())
    # borrowing above 100% costs the cash rate (via the (1-held) term) plus a spread
    financing = (held - 1).clip(lower=0) * lev_spread / ANN
    return pd.DataFrame({"net": gross - cost - financing, "gross": gross, "held": held,
                         "cost": cost + financing})


def rebound_flag(vix: pd.Series, peak_win: int = 10, rel: float = 1.4, fall: float = 0.9,
                 med_win: int = 252) -> pd.Series:
    """Causal 'post-stress rebound' state: VIX recently spiked well above its own 1y median
    and has since fallen at least 10% from that peak."""
    peak = vix.rolling(peak_win).max()
    med = vix.rolling(med_win, min_periods=120).median()
    return ((peak >= rel * med) & (vix <= fall * peak)).astype(float)


def apply_rebound(sig: pd.Series, flag: pd.Series, floor: float) -> pd.Series:
    """While the rebound flag is on, hold at least `floor` exposure."""
    return np.maximum(sig, flag.reindex(sig.index).fillna(0.0) * floor)


def trend_filter_baseline(px: pd.Series, ret: pd.Series, tv: float = 0.12, cap: float = 1.0,
                          window: int = 200) -> pd.Series:
    """No-HMM benchmark: realised-vol target, switched off below the 200-day average."""
    rv = ret.rolling(21).std() * np.sqrt(ANN)
    up = (px > px.rolling(window).mean()).astype(float)
    return hysteresis((tv / rv).clip(0, cap) * up, 0.1)


def build_signal(p: pd.DataFrame, ret: pd.Series, variant: str, lam: float = 0.5,
                 band: float = 0.1, target_vol: float = 0.11, cap: float = 1.0) -> pd.Series:
    tgt = target_position(p, variant, lam, target_vol, cap)
    sig = tgt if variant == "A" else hysteresis(tgt, band)
    if variant == "C":
        sig = vol_target(sig, ret, target_vol)
    return sig
