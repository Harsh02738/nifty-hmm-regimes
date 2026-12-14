"""Variance forecasters. Every function returns a DataFrame indexed by forecast origin t
(columns = horizons h) holding the forecast of the average DAILY variance over t+1..t+h,
using only information available at the close of t. Parameters are refit on blocks that
mirror the HMM walk-forward schedule: block k uses data strictly before its first origin.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .realized import FLOOR, forward_average

HORIZONS = (1, 5, 21)
ANN = 252


def make_blocks(index: pd.Index, refit_dates: list[pd.Timestamp]) -> list[tuple[int, int]]:
    """Positions (i, j) in `index` of each refit block: origins i..j-1, params fit on [:i]."""
    pos = [int(index.get_loc(d)) for d in refit_dates] + [len(index)]
    return list(zip(pos[:-1], pos[1:]))


def _empty(index_slice: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(index=index_slice, columns=list(HORIZONS), dtype=float)


# ---------- parameter-free ----------
def naive_expanding(rv: pd.Series, test_index: pd.Index) -> pd.DataFrame:
    m = rv.expanding(60).mean().reindex(test_index)
    return pd.DataFrame({h: m for h in HORIZONS})


def ewma(ret: pd.Series, test_index: pd.Index, lam: float = 0.94) -> pd.DataFrame:
    s2 = (ret**2).ewm(alpha=1 - lam, adjust=False).mean().reindex(test_index)
    return pd.DataFrame({h: s2 for h in HORIZONS})


def vix_raw(vix: pd.Series, test_index: pd.Index) -> pd.DataFrame:
    v = ((vix / 100) ** 2 / ANN).reindex(test_index)
    return pd.DataFrame({h: v for h in HORIZONS})


# ---------- OLS-based: HAR and calibrated VIX ----------
def _design_har(rv: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"d": rv, "w": rv.rolling(5).mean(), "m": rv.rolling(22).mean()})


def _ols_forecast(X: pd.DataFrame, y: pd.Series, h: int, blocks, full_index,
                  floor_q: float = 0.01) -> pd.Series:
    """Expanding OLS refit per block. The target of row t averages rv over t+1..t+h, so a fit
    made before origin i may only use rows t <= i-1-h (targets fully observed before i)."""
    out = pd.Series(np.nan, index=full_index)
    for i, j in blocks:
        n_tr = i - h
        Xt, yt = X.iloc[:n_tr], y.iloc[:n_tr]
        ok = Xt.notna().all(axis=1) & yt.notna()
        if ok.sum() < 100:
            continue
        A = np.column_stack([np.ones(ok.sum()), Xt[ok].to_numpy()])
        beta, *_ = np.linalg.lstsq(A, yt[ok].to_numpy(), rcond=None)
        Xf = X.iloc[i:j]
        pred = np.column_stack([np.ones(len(Xf)), Xf.to_numpy()]) @ beta
        floor = max(float(np.quantile(yt[ok], floor_q)), FLOOR)
        out.iloc[i:j] = np.maximum(pred, floor)
    return out


def har(rv: pd.Series, blocks, test_index: pd.Index) -> pd.DataFrame:
    X = _design_har(rv)
    return pd.DataFrame({h: _ols_forecast(X, forward_average(rv, h), h, blocks, rv.index)
                         .reindex(test_index) for h in HORIZONS})


def vix_calibrated(vix: pd.Series, rv: pd.Series, blocks, test_index: pd.Index) -> pd.DataFrame:
    X = pd.DataFrame({"v": (vix / 100) ** 2 / ANN})
    return pd.DataFrame({h: _ols_forecast(X, forward_average(rv, h), h, blocks, rv.index)
                         .reindex(test_index) for h in HORIZONS})


# ---------- GARCH family via `arch` ----------
def garch_family(ret: pd.Series, blocks, full_index: pd.Index, test_index: pd.Index,
                 kind: str = "garch") -> pd.DataFrame:
    from arch import arch_model

    spec = {"garch": dict(vol="GARCH", o=0), "gjr": dict(vol="GARCH", o=1),
            "egarch": dict(vol="EGARCH", o=1)}[kind]
    method = "simulation" if kind == "egarch" else "analytic"
    r = ret.dropna() * 100.0
    pieces = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, j in blocks:
            d0, dlast = full_index[i], full_index[j - 1]
            p0 = r.index.get_loc(d0)
            p1 = r.index.get_loc(dlast) + 1
            train, sub = r.iloc[:p0], r.iloc[:p1]
            res = arch_model(train, mean="Constant", p=1, q=1, dist="t", rescale=False,
                             **spec).fit(disp="off", options={"maxiter": 500})
            fixed = arch_model(sub, mean="Constant", p=1, q=1, dist="t", rescale=False,
                               **spec).fix(res.params)
            kw = dict(horizon=max(HORIZONS), start=d0, align="origin", reindex=False)
            if method == "simulation":
                kw.update(method="simulation", simulations=400)
            v = fixed.forecast(**kw).variance / 1e4        # %^2 -> decimal^2, daily
            pieces.append(pd.DataFrame({h: v.iloc[:, :h].mean(axis=1) for h in HORIZONS}))
    return pd.concat(pieces).reindex(test_index)
