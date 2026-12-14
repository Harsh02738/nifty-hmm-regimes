"""Forecast evaluation: loss functions, Diebold-Mariano, Mincer-Zarnowitz, MCS, encompassing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def qlike(rv: pd.Series, f: pd.Series) -> pd.Series:
    """Patton (2011) QLIKE: robust to noise in the volatility proxy. 0 at a perfect forecast."""
    x = rv / f
    return x - np.log(x) - 1.0


def sq_err(rv: pd.Series, f: pd.Series) -> pd.Series:
    return (rv - f) ** 2


def dm_test(loss_a: pd.Series, loss_b: pd.Series, h: int) -> dict:
    """Diebold-Mariano with Bartlett HAC variance and Harvey-Leybourne-Newbold correction.
    Negative statistic => model A has the lower loss (is better)."""
    d = (loss_a - loss_b).dropna().to_numpy()
    n = len(d)
    lags = max(h - 1, 0)
    dm = d - d.mean()
    gamma0 = (dm @ dm) / n
    var = gamma0
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        var += 2 * w * (dm[k:] @ dm[:-k]) / n
    var = max(var, 1e-18)
    stat = d.mean() / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat_c = stat * hln
    p = 2 * (1 - stats.t.cdf(abs(stat_c), df=n - 1))
    return {"dm": float(stat_c), "p": float(p), "mean_diff": float(d.mean())}


def mz_regression(rv: pd.Series, f: pd.Series, h: int) -> dict:
    """RV = a + b*F + e with Newey-West errors; Wald test of (a, b) = (0, 1). Scaled to %^2."""
    df = pd.concat([rv.rename("rv"), f.rename("f")], axis=1).dropna() * 1e4
    res = sm.OLS(df["rv"], sm.add_constant(df[["f"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": h + 4})
    name = "f"
    w = res.wald_test("const = 0, f = 1", scalar=True)
    return {"alpha": float(res.params["const"]), "beta": float(res.params[name]),
            "t_beta_vs_1": float((res.params[name] - 1) / res.bse[name]),
            "wald_p": float(w.pvalue), "r2": float(res.rsquared)}


def encompassing(rv: pd.Series, forecasts: dict[str, pd.Series], h: int) -> pd.DataFrame:
    """RV on several forecasts jointly (HAC). Coefficients and t-stats show which model carries
    incremental information once the others are in the regression."""
    df = pd.concat([rv.rename("rv")] + [v.rename(k) for k, v in forecasts.items()], axis=1).dropna() * 1e4
    X = sm.add_constant(df.drop(columns="rv"))
    res = sm.OLS(df["rv"], X).fit(cov_type="HAC", cov_kwds={"maxlags": int(1.5 * h) + 5})
    return pd.DataFrame({"coef": res.params, "t": res.tvalues, "p": res.pvalues}).assign(r2=res.rsquared)


def mcs_set(losses: pd.DataFrame, h: int, size: float = 0.10, reps: int = 1000, seed: int = 0) -> list[str]:
    from arch.bootstrap import MCS

    L = losses.dropna()
    m = MCS(L, size=size, reps=reps, block_size=max(h, 10), method="R", seed=seed)
    m.compute()
    return list(m.included)
