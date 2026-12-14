"""Performance statistics, block bootstrap and (probabilistic / deflated) Sharpe."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

ANN = 252


def sharpe(r: pd.Series | np.ndarray, rf: float = 0.0) -> float:
    r = np.asarray(r, float) - rf / ANN
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(ANN)) if sd > 0 else np.nan


def max_drawdown(r: pd.Series) -> tuple[float, int]:
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    under = (dd < 0).astype(int)
    runs = under.groupby((under == 0).cumsum()).cumsum()
    return float(dd.min()), int(runs.max())


def summarize(r: pd.Series, held: pd.Series | None = None, rf: float = 0.0) -> dict:
    r = r.dropna()
    eq = (1 + r).prod()
    yrs = len(r) / ANN
    mdd, mdd_days = max_drawdown(r)
    down = r[r < 0].std(ddof=1)
    cagr = eq ** (1 / yrs) - 1
    out = {"CAGR": cagr, "Vol": r.std(ddof=1) * np.sqrt(ANN), "Sharpe": sharpe(r, rf),
           "Sortino": (r.mean() - rf / ANN) / down * np.sqrt(ANN) if down > 0 else np.nan,
           "MaxDD": mdd, "MaxDD_days": mdd_days,
           "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan}
    if held is not None:
        out["Exposure"] = float(held.reindex(r.index).mean())
        out["Turnover_ann"] = float(held.reindex(r.index).diff().abs().sum() / yrs)
    return out


def extended(r: pd.Series, bench: pd.Series | None = None, rf: float = 0.0) -> dict:
    """Wider risk panel. Each ratio is a different lens, so report them together, with the
    benchmark on the same panel; do not pick the flattering one after the fact."""
    r = r.dropna()
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    ulcer = float(np.sqrt((dd**2).mean()))
    cagr = eq.iloc[-1] ** (ANN / len(r)) - 1
    var95 = np.percentile(r, 5)
    cvar95 = float(r[r <= var95].mean())
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    monthly = (1 + r).resample("ME").prod() - 1
    out = {
        "Ulcer_index": ulcer,
        "Martin(CAGR/Ulcer)": cagr / ulcer if ulcer > 0 else np.nan,
        "CVaR95_daily": cvar95,
        "Omega(0)": float(gains / losses) if losses > 0 else np.nan,
        "Gain_to_pain_monthly": float(monthly.sum() / -monthly[monthly < 0].sum())
        if (monthly < 0).any() else np.nan,
        "Worst_month": float(monthly.min()),
        "Pct_time_DD_gt10": float((dd < -0.10).mean()),
        "Skew": float(st.skew(r)),
    }
    if bench is not None:
        b = bench.reindex(r.index)
        up, dn = b > 0, b < 0
        out["Upside_capture"] = float(r[up].mean() / b[up].mean())
        out["Downside_capture"] = float(r[dn].mean() / b[dn].mean())
    return out


def block_bootstrap_dsharpe(a: pd.Series, b: pd.Series, n_boot: int = 2000,
                            block: int = 21, seed: int = 0) -> dict:
    """Paired circular block bootstrap of Sharpe(a) - Sharpe(b)."""
    a, b = a.align(b, join="inner")
    x, y = a.to_numpy(), b.to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        starts = rng.integers(0, n, n_blocks)
        idx = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        diffs[k] = sharpe(x[idx]) - sharpe(y[idx])
    obs = sharpe(x) - sharpe(y)
    return {"dSharpe": obs, "lo": float(np.percentile(diffs, 2.5)),
            "hi": float(np.percentile(diffs, 97.5)),
            "p_le_0": float((diffs <= 0).mean())}


def psr(r: pd.Series, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado): P(true SR > benchmark)."""
    r = np.asarray(r, float)
    n = len(r)
    sr = r.mean() / r.std(ddof=1)               # per-period
    g3, g4 = st.skew(r), st.kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(st.norm.cdf((sr - sr_benchmark / np.sqrt(ANN)) * np.sqrt(n - 1) / denom))


def dsr(r: pd.Series, trial_sharpes_annual: list[float]) -> float:
    """Deflated Sharpe ratio: PSR against the expected maximum SR of N tried variants."""
    N = len(trial_sharpes_annual)
    if N < 2:
        return psr(r)
    sd = np.std(trial_sharpes_annual, ddof=1) / np.sqrt(ANN)  # per-period
    g = 0.5772156649
    emax = sd * ((1 - g) * st.norm.ppf(1 - 1 / N) + g * st.norm.ppf(1 - 1 / (N * np.e)))
    return psr(r, sr_benchmark=emax * np.sqrt(ANN))
