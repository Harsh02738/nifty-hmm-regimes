import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regimes import hmm  # noqa: E402
from regimes.volforecast import econ_value, evaluate, models, realized  # noqa: E402


def synth_ohlc(n=1500, seed=0, sigma=0.01):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2008-01-01", periods=n)
    steps = 600
    path = np.cumsum(rng.normal(0, sigma / np.sqrt(steps), (n, steps)), axis=1)
    c = 5000 * np.exp(np.cumsum(path[:, -1]))
    o = np.r_[5000, c[:-1]]                       # no overnight gap
    scale = np.exp(np.cumsum(path[:, -1]) - path[:, -1])
    hi = 5000 * scale * np.exp(np.maximum(path.max(1), 0.0))
    lo = 5000 * scale * np.exp(np.minimum(path.min(1), 0.0))
    vix = np.full(n, sigma * np.sqrt(252) * 100)
    return pd.DataFrame({"nifty": c, "n_open": o, "n_high": hi, "n_low": lo, "vix": vix}, index=idx)


def test_gk_variance_is_roughly_unbiased():
    df = synth_ohlc()
    rv = realized.garman_klass(df["n_open"], df["n_high"], df["n_low"], df["nifty"]).dropna()
    # fine discretisation (600 steps): small residual bias; allow 10%
    assert abs(rv.mean() / 0.01**2 - 1) < 0.10


def test_qlike_minimised_at_truth():
    rng = np.random.default_rng(1)
    true = 1e-4
    rv = pd.Series(true * rng.chisquare(1, 20000))  # E[rv] = true
    scales = [0.5, 0.8, 1.0, 1.25, 2.0]
    losses = [evaluate.qlike(rv, pd.Series(true * s, index=rv.index)).mean() for s in scales]
    assert int(np.argmin(losses)) == 2


def test_dm_equal_accuracy_rejects_about_five_percent():
    rng = np.random.default_rng(2)
    rej = 0
    for _ in range(300):
        a, b = pd.Series(rng.normal(1, 0.3, 400) ** 2), pd.Series(rng.normal(1, 0.3, 400) ** 2)
        rej += evaluate.dm_test(a, b, h=1)["p"] < 0.05
    assert 0.02 < rej / 300 < 0.10


def test_dm_detects_better_model():
    rng = np.random.default_rng(3)
    good = pd.Series(rng.normal(1.0, 0.1, 500) ** 2)
    bad = pd.Series(rng.normal(1.5, 0.1, 500) ** 2)
    r = evaluate.dm_test(good, bad, h=1)
    assert r["dm"] < 0 and r["p"] < 0.01


def test_hmm_forecast_matches_matrix_power():
    A = np.array([[0.9, 0.1], [0.3, 0.7]])
    var = np.array([1e-4, 9e-4])
    P = np.array([[1.0, 0.0], [0.2, 0.8]])
    f3 = hmm.hmm_var_forecast(P, A, var, 3)
    manual = [(P @ np.linalg.matrix_power(A, j) @ var) for j in (1, 2, 3)]
    assert np.allclose(f3, np.mean(manual, axis=0))
    # long horizon converges to the stationary variance
    far = hmm.hmm_var_forecast(P, A, var, 500)
    st_ = hmm.stationary(A)
    assert np.allclose(far, st_ @ var, rtol=0.05)


def test_forecasts_do_not_use_future_data():
    df = synth_ohlc(1400)
    rv = realized.proxy_gk_overnight(df)
    idx = df.index
    blocks = models.make_blocks(idx, [idx[900], idx[1000], idx[1100]])
    base = models.har(rv, blocks, idx[900:])
    T = 1050
    df2 = df.copy()
    df2.iloc[T:, :] = df2.iloc[T:, :] * 1.7
    rv2 = realized.proxy_gk_overnight(df2)
    pert = models.har(rv2, blocks, idx[900:])
    cut = idx[T - 1]
    pd.testing.assert_frame_equal(base.loc[:cut], pert.loc[:cut])
    e1 = models.ewma(np.log(df["nifty"]).diff(), idx[900:])
    e2 = models.ewma(np.log(df2["nifty"]).diff(), idx[900:])
    pd.testing.assert_frame_equal(e1.loc[:cut], e2.loc[:cut])


def test_performance_fee_zero_when_identical_and_positive_for_better():
    rng = np.random.default_rng(5)
    r = pd.Series(rng.normal(0.0004, 0.01, 2000), index=pd.bdate_range("2010-01-01", periods=2000))
    assert abs(econ_value.performance_fee(r, r)) < 1e-9
    assert econ_value.performance_fee(r + 0.0002, r) > 0.03
