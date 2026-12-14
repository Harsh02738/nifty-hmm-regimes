"""Download, validate and cache Nifty 50 + India VIX daily data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "nifty_vix.parquet"


def download(start: str = "2007-09-01", end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(["^NSEI", "^INDIAVIX"], start=start, end=end,
                      auto_adjust=False, progress=False)
    px = pd.DataFrame({
        "nifty": raw["Close"]["^NSEI"], "vix": raw["Close"]["^INDIAVIX"],
        "n_open": raw["Open"]["^NSEI"], "n_high": raw["High"]["^NSEI"],
        "n_low": raw["Low"]["^NSEI"],
    })
    return px


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Align, drop non-positive / missing prints and obvious stale VIX runs."""
    df = df.sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["nifty", "vix"])
    df = df[(df["nifty"] > 0) & (df["vix"] > 0)]
    # OHLC range columns: keep the row but blank out impossible bars (zero / inverted / outside)
    if "n_high" in df:
        o, h, l_, c = df["n_open"], df["n_high"], df["n_low"], df["nifty"]
        bad = ~((l_ > 0) & (h >= l_) & (h >= c) & (l_ <= c) & (h >= o) & (l_ <= o))
        df.loc[bad, ["n_open", "n_high", "n_low"]] = np.nan
    # stale VIX: identical close for 5+ consecutive sessions is a data artefact
    stale = df["vix"].diff().eq(0).rolling(5).sum().ge(5)
    df = df[~stale]
    return df


def load(refresh: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not refresh:
        cached = pd.read_parquet(CACHE)
        if "n_high" in cached:
            return cached
        refresh = True  # old cache has closes only: re-download with OHLC
    df = validate(download())
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE)
    return df


def summary(df: pd.DataFrame) -> dict:
    r = np.log(df["nifty"]).diff().dropna()
    return {
        "start": df.index[0].date(), "end": df.index[-1].date(), "n": len(df),
        "max_abs_ret_pct": float(100 * r.abs().max()),
        "vix_min": float(df["vix"].min()), "vix_max": float(df["vix"].max()),
        "max_gap_days": int(df.index.to_series().diff().dt.days.max()),
    }


if __name__ == "__main__":
    d = load(refresh=True)
    print(summary(d))
