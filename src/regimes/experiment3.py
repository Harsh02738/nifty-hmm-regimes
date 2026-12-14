"""Round 3: do Markov regimes add information about Nifty volatility beyond VIX and HAR?

Out-of-sample 2013-2026 horse race at 1, 5 and 21 trading days. All forecasters use data up to
the forecast origin only and are refit on the same quarterly schedule as the HMM.
Run: PYTHONPATH=src python -m regimes.experiment3
"""
from __future__ import annotations

import pickle
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from . import data, features, metrics, strategy  # noqa: E402
from .run import CONFIGS, FIG, RES, _wf  # noqa: E402
from .volforecast import econ_value, evaluate, models, realized  # noqa: E402
from .walkforward import full_sample_forecasts  # noqa: E402

warnings.filterwarnings("ignore")
HS = models.HORIZONS
HMM_CFG = {"HMM-K3": "main_K3", "HMM-K2": "K2", "HMM-K3-trend": "trend_K3",
           "HMM-K2-trend": "trend_K2", "HMM-K3-noVIX": "novix_K3"}
BENCH = "HAR"
PERIODS = {"full 2013-26": ("2013-01-01", "2026-12-31"), "2013-19": ("2013-01-01", "2019-12-31"),
           "2020-26": ("2020-01-01", "2026-12-31"), "COVID 2020": ("2020-02-15", "2020-12-31"),
           "2022": ("2022-01-01", "2022-12-31")}
CACHE_WF = RES / "wf_cache_v3.pkl"
CACHE_FC = RES / "v3_forecasts.pkl"


def get_wf3(feat):
    wf = pickle.load(open(CACHE_WF, "rb")) if CACHE_WF.exists() else {}
    need = {n: CONFIGS[n] for n in HMM_CFG.values() if n not in wf}
    if need:
        out = Parallel(n_jobs=-1)(delayed(_wf)(n, c, feat) for n, c in need.items())
        wf.update(dict(out))
        pickle.dump(wf, open(CACHE_WF, "wb"))
    return wf


def build_forecasts(df, wf):
    ret = np.log(df["nifty"]).diff()
    rv = realized.proxy_gk_overnight(df)
    base = wf["main_K3"]
    test_index = base.probs.index
    blocks = models.make_blocks(df.index, [r["date"] for r in base.refits])
    F = {
        "Naive": models.naive_expanding(rv, test_index),
        "EWMA": models.ewma(ret, test_index),
        "VIX raw": models.vix_raw(df["vix"], test_index),
        "VIX cal": models.vix_calibrated(df["vix"], rv, blocks, test_index),
        "HAR": models.har(rv, blocks, test_index),
    }
    gar = Parallel(n_jobs=3)(delayed(models.garch_family)(ret, blocks, df.index, test_index, k)
                             for k in ("garch", "gjr", "egarch"))
    F["GARCH-t"], F["GJR-t"], F["EGARCH-t"] = gar
    for name, cfg in HMM_CFG.items():
        P = wf[cfg].probs.reindex(test_index)
        F[name] = pd.DataFrame({h: P[f"fv{h}"] for h in HS})
    X = features.select(features.build(df), "base")
    leak = full_sample_forecasts(X, K=3, n_restarts=10).reindex(test_index)
    F["HMM-K3 LEAKY (full-sample, smoothed)"] = pd.DataFrame({h: leak[f"fv{h}"] for h in HS})
    return F, test_index


def main():
    RES.mkdir(exist_ok=True)
    df = data.load()
    feat = features.build(df)
    wf = get_wf3(feat)
    if CACHE_FC.exists():
        F, test_index = pickle.load(open(CACHE_FC, "rb"))
    else:
        F, test_index = build_forecasts(df, wf)
        pickle.dump((F, test_index), open(CACHE_FC, "wb"))

    rv_main = realized.proxy_gk_overnight(df)
    rv_alt = realized.proxy_sq_return(df)
    targets = {"gk": rv_main, "sq": rv_alt}
    names = list(F)
    pd.set_option("display.width", 250)

    # ---- losses by horizon / period / proxy ----
    rows = []
    for proxy, rv in targets.items():
        for h in HS:
            y = realized.forward_average(rv, h).reindex(test_index)
            for per, (a, b) in PERIODS.items():
                for m in names:
                    f = F[m][h]
                    ok = y.notna() & f.notna()
                    sl = ok & (y.index >= a) & (y.index <= b)
                    if sl.sum() < 30:
                        continue
                    rows.append({"proxy": proxy, "h": h, "period": per, "model": m, "n": int(sl.sum()),
                                 "QLIKE": evaluate.qlike(y[sl], f[sl]).mean(),
                                 "MSE_e8": evaluate.sq_err(y[sl], f[sl]).mean() * 1e8})
    L = pd.DataFrame(rows)
    L.to_csv(RES / "v3_losses.csv", index=False)

    main_tab = L[(L.proxy == "gk") & (L.period == "full 2013-26")].pivot(index="model", columns="h", values="QLIKE")
    main_tab = main_tab.loc[names]
    print("QLIKE (GK+overnight proxy, full OOS) - lower is better\n", main_tab.round(4).to_string())

    # ---- DM vs HAR, MCS, MZ ----
    dm_rows, mz_rows, mcs_rows = [], [], {}
    for h in HS:
        y = realized.forward_average(rv_main, h).reindex(test_index)
        losses = pd.DataFrame({m: evaluate.qlike(y, F[m][h]) for m in names if "LEAKY" not in m})
        losses = losses[y.notna()].dropna()
        for m in losses.columns:
            if m == BENCH:
                continue
            r = evaluate.dm_test(losses[m], losses[BENCH], h)
            dm_rows.append({"h": h, "model": m, "mean_QLIKE_diff_vs_HAR": r["mean_diff"],
                            "DM": r["dm"], "p": r["p"]})
        mcs_rows[h] = evaluate.mcs_set(losses, h)
        for m in names:
            r = evaluate.mz_regression(y, F[m][h], h)
            mz_rows.append({"h": h, "model": m, **r})
    DM = pd.DataFrame(dm_rows)
    MZ = pd.DataFrame(mz_rows)
    DM.to_csv(RES / "v3_dm_vs_har.csv", index=False)
    MZ.to_csv(RES / "v3_mincer_zarnowitz.csv", index=False)
    pd.Series({h: ", ".join(v) for h, v in mcs_rows.items()}).to_csv(RES / "v3_mcs_90.csv", header=["models in 90% MCS"])
    print("\nDM test vs HAR (negative = better than HAR):\n", DM.round(4).to_string(index=False))
    print("\nModel Confidence Set (90%):", mcs_rows)
    print("\nMincer-Zarnowitz (beta near 1, alpha near 0 is unbiased):\n",
          MZ[MZ.model.isin(["VIX raw", "VIX cal", "HAR", "GARCH-t", "HMM-K3", "HMM-K2", "HMM-K3-noVIX"])].round(3).to_string(index=False))

    # ---- encompassing: does the HMM add information beyond HAR and VIX? ----
    enc = []
    for h in HS:
        y = realized.forward_average(rv_main, h).reindex(test_index)
        for hm in ("HMM-K3", "HMM-K2", "HMM-K3-noVIX"):
            e = evaluate.encompassing(y, {"HAR": F["HAR"][h], "VIX cal": F["VIX cal"][h], hm: F[hm][h]}, h)
            e["h"], e["hmm"] = h, hm
            enc.append(e.reset_index().rename(columns={"index": "term"}))
    ENC = pd.concat(enc)
    ENC.to_csv(RES / "v3_encompassing.csv", index=False)
    print("\nEncompassing regression RV ~ HAR + VIXcal + HMM (coef, HAC t):\n",
          ENC[ENC.term.str.startswith("HMM")].round(3).to_string(index=False))

    # ---- economic value of volatility timing (21-day forecasts) ----
    ret_s = df["nifty"].pct_change()
    bh = strategy.run(ret_s.reindex(test_index), pd.Series(1.0, index=test_index), 0.0, 0.06)["net"]
    ev = []
    run_ev, expo = {}, {}
    for m in names:
        sig = econ_value.vol_timed_signal(F[m][21].astype(float).ffill())
        out = strategy.run(ret_s.reindex(test_index), sig, 10.0, 0.06)
        run_ev[m], expo[m] = out["net"], out["held"].mean()
    for m, r in run_ev.items():
        s = metrics.summarize(r, rf=0.06)
        ev.append({"model": m, "Sharpe(exc)": s["Sharpe"], "CAGR": s["CAGR"], "MaxDD": s["MaxDD"],
                   "Calmar": s["Calmar"], "fee_vs_BH_bps": econ_value.performance_fee(r, bh) * 1e4,
                   "fee_vs_HAR_bps": econ_value.performance_fee(r, run_ev["HAR"]) * 1e4,
                   "fee_vs_Naive_bps": econ_value.performance_fee(r, run_ev["Naive"]) * 1e4,
                   "avg_exposure": expo[m]})
    s = metrics.summarize(bh, rf=0.06)
    ev.append({"model": "Buy & hold", "Sharpe(exc)": s["Sharpe"], "CAGR": s["CAGR"], "MaxDD": s["MaxDD"],
               "Calmar": s["Calmar"], "fee_vs_BH_bps": 0.0,
               "fee_vs_HAR_bps": econ_value.performance_fee(bh, run_ev["HAR"]) * 1e4,
               "fee_vs_Naive_bps": econ_value.performance_fee(bh, run_ev["Naive"]) * 1e4,
               "avg_exposure": 1.0})
    EV = pd.DataFrame(ev)
    EV.to_csv(RES / "v3_economic_value.csv", index=False)
    print("\nEconomic value of vol timing (target 12%, cap 1.0, 10 bps, cash 6%, gamma=5):\n", EV.round(3).to_string(index=False))

    # ---- detection latency event study ----
    px = df["nifty"]
    rv21 = np.log(px).diff().rolling(21).std() * np.sqrt(252)
    probs = wf["main_K3"].probs
    events = {"2013 taper tantrum": ("2013-04-01", "2013-09-30"), "2015 China deval": ("2015-01-01", "2015-09-30"),
              "2018 IL&FS/Oct": ("2018-06-01", "2018-11-30"), "COVID 2020": ("2020-01-01", "2020-04-30"),
              "2022 bear": ("2021-09-01", "2022-07-30")}
    er = []
    for name, (a, b) in events.items():
        w = px.loc[a:b]
        peak = w.idxmax()
        after = px.loc[peak:b]
        dd = after / after.cummax() - 1
        pos = {d: i for i, d in enumerate(px.index)}

        def lag(cond):
            d = cond.loc[peak:b]
            hit = d[d].index
            return int(pos[hit[0]] - pos[peak]) if len(hit) else None
        er.append({"event": name, "peak": peak.date(), "min_dd": float(dd.min()),
                   "days_to_-10%": lag((px / px.loc[peak:].cummax() - 1) <= -0.10),
                   "days_to_HMM_hv>0.5": lag(probs["p_hv"] > 0.5),
                   "days_to_HMM_hv+bear>0.5": lag((probs["p_hv"] + probs["p_bear"]) > 0.5),
                   "days_to_VIX>25": lag(df["vix"] > 25), "days_to_RV21>25%": lag(rv21 > 0.25)})
    ER = pd.DataFrame(er)
    ER.to_csv(RES / "v3_detection_latency.csv", index=False)
    print("\nDetection latency (trading days after market peak; None = never flagged):\n", ER.to_string(index=False))

    # ---- figures ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)
    show = ["Naive", "EWMA", "VIX raw", "VIX cal", "HAR", "GARCH-t", "GJR-t", "EGARCH-t",
            "HMM-K3", "HMM-K2", "HMM-K3-noVIX"]
    for ax, h in zip(axes, HS):
        v = main_tab.loc[show, h]
        cols = ["tab:blue" if m.startswith("HMM") else "grey" for m in show]
        ax.barh(show, v.values, color=cols)
        ax.set_title(f"QLIKE, horizon {h}d (lower is better)")
        ax.invert_yaxis()
        ax.set_xlim(v.min() * 0.9, v.max() * 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "v3_qlike.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    y = realized.forward_average(rv_main, 21).reindex(test_index)
    w = slice("2019-10-01", "2020-12-31")
    ann = lambda s: np.sqrt(s.loc[w] * 252) * 100  # noqa: E731
    ax.plot(ann(y), color="black", lw=1.4, label="realized (next 21d)")
    for m, c in (("HAR", "tab:green"), ("VIX cal", "tab:orange"), ("HMM-K3", "tab:blue")):
        ax.plot(ann(F[m][21]), color=c, lw=1.1, label=m)
    ax.set_title("21-day volatility forecasts around COVID (annualised %)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "v3_covid_forecasts.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
