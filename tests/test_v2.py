import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from regimes import features, strategy  # noqa: E402
from test_regimes import synthetic  # noqa: E402


def test_trend_features_are_causal():
    df = synthetic(900)
    T = 700
    a = features.select(features.build(df), "trend")
    df2 = df.copy()
    df2.iloc[T:, :] = df2.iloc[T:, :] * np.random.default_rng(3).uniform(0.5, 1.5, (len(df2) - T, 2))
    b = features.select(features.build(df2), "trend")
    cut = df.index[T - 1]
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])


def test_rebound_flag_is_causal_and_fires_after_spike():
    idx = pd.bdate_range("2020-01-01", periods=400)
    vix = pd.Series(15.0, index=idx)
    vix.iloc[300:303] = [30, 32, 28]      # spike then fade
    vix.iloc[303:] = 20
    f = strategy.rebound_flag(vix)
    assert f.iloc[:300].sum() == 0
    assert f.iloc[303] == 1                # after the peak, VIX has fallen >10%
    f2 = strategy.rebound_flag(vix.iloc[:310])
    pd.testing.assert_series_equal(f.iloc[:310], f2)


def test_leverage_financing_cost():
    idx = pd.bdate_range("2020-01-01", periods=30)
    ret = pd.Series(0.0, index=idx)
    sig = pd.Series(1.5, index=idx)
    out = strategy.run(ret, sig, cost_bps=0, cash_rate=0.0, lev_spread=0.01)
    # 0.5 borrowed at 1% a year, charged daily from day 1
    assert abs(out["cost"].iloc[5] - 0.5 * 0.01 / 252) < 1e-12


def test_floor_never_lowers_position():
    idx = pd.bdate_range("2020-01-01", periods=5)
    sig = pd.Series([0.2, 1.2, 0.0, 0.5, 1.0], index=idx)
    flag = pd.Series([1, 1, 0, 1, 0], index=idx, dtype=float)
    out = strategy.apply_rebound(sig, flag, 1.0)
    assert (out >= sig).all() and out.iloc[2] == 0.0 and out.iloc[1] == 1.2
