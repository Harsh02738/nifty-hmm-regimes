import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regimes import features, hmm, strategy  # noqa: E402
from regimes.walkforward import walk_forward  # noqa: E402


def synthetic(n=1500, seed=1):
    """Two-regime market: calm drift-up / stressed high-vol, persistent switching."""
    rng = np.random.default_rng(seed)
    s, rets, vix = 0, [], []
    for _ in range(n):
        if rng.random() < (0.02 if s == 0 else 0.05):
            s = 1 - s
        mu, sg = (0.0006, 0.008) if s == 0 else (-0.001, 0.02)
        rets.append(rng.normal(mu, sg))
        vix.append(max(8.0, sg * np.sqrt(252) * 100 + rng.normal(0, 1.5)))
    idx = pd.bdate_range("2008-01-01", periods=n)
    return pd.DataFrame({"nifty": 5000 * np.exp(np.cumsum(rets)), "vix": vix}, index=idx)


def test_no_lookahead():
    df = synthetic()
    X = features.select(features.build(df))
    T = 1100
    kw = dict(K=2, first_test=str(X.index[700].date()), refit_every=63, n_restarts=3)
    base = walk_forward(X, **kw).probs
    df2 = df.copy()
    df2.iloc[T:, :] = df2.iloc[T:, :] * np.random.default_rng(9).uniform(0.5, 1.5, (len(df2) - T, 2))
    X2 = features.select(features.build(df2))
    pert = walk_forward(X2, **kw).probs
    cut = X.index[T - 30]  # features use <=21 days of lookback; stay clear of the seam
    a, b = base.loc[:cut], pert.loc[:cut]
    pd.testing.assert_frame_equal(a, b, atol=1e-9)


def test_state_ordering_stable_across_refits():
    df = synthetic()
    X = features.select(features.build(df))
    res = walk_forward(X, K=2, first_test=str(X.index[700].date()), refit_every=63, n_restarts=3)
    # the stressed label must always be the state with the higher volatility mean
    for r in res.refits:
        vol_col = list(X.columns).index("rv10")
        m = r["means"][:, vol_col]
        assert m[r["labels"]["hv"]] > m[r["labels"]["bull"]]


def test_filtered_probs_are_valid_and_causal():
    df = synthetic(600)
    X = features.select(features.build(df)).to_numpy()
    Z = (X - X.mean(0)) / X.std(0)
    m = hmm.fit_hmm(Z, 2, n_restarts=2)
    full = hmm.filtered_probs(m, Z)
    part = hmm.filtered_probs(m, Z[:300])
    assert np.allclose(full.sum(1), 1)
    assert np.allclose(full[:300], part)


def test_zero_turnover_zero_cost():
    idx = pd.bdate_range("2020-01-01", periods=50)
    ret = pd.Series(np.random.default_rng(0).normal(0, 0.01, 50), index=idx)
    sig = pd.Series(1.0, index=idx)
    out = strategy.run(ret, sig, cost_bps=50)
    assert out["cost"].iloc[0] == 0                 # signal.shift(1) -> flat on day 0
    assert abs(out["cost"].iloc[1] - 0.005) < 1e-12  # one entry: 50 bps on |0 -> 1|
    assert out["cost"].iloc[2:].sum() == 0          # no turnover afterwards -> no cost


def test_execution_lag():
    idx = pd.bdate_range("2020-01-01", periods=5)
    ret = pd.Series([0.0, 0.10, 0.0, 0.0, 0.0], index=idx)
    sig = pd.Series([1.0, 0, 0, 0, 0], index=idx)  # decided on day 0 -> earns day 1
    out = strategy.run(ret, sig, cost_bps=0)
    assert abs(out["net"].iloc[1] - 0.10) < 1e-12
