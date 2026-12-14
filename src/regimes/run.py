"""End-to-end pipeline: python -m regimes.run  (run from repo root with PYTHONPATH=src)."""
from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402

from . import data, features, hmm, metrics, strategy  # noqa: E402
from .walkforward import full_sample_smoothed, walk_forward  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FIG = RES / "figures"
FIRST_TEST = "2013-01-01"
COST_BPS = 10.0
CASH = 0.0           # cash earns 0 in the headline run (stated in README); 6% in robustness
N_RESTARTS = 10

CONFIGS = {
    "main_K3": dict(K=3, feat="base", window=None, refit=63),
    "K2": dict(K=2, feat="base", window=None, refit=63),
    "roll5y_K3": dict(K=3, feat="base", window=1260, refit=63),
    "novix_K3": dict(K=3, feat="no_vix", window=None, refit=63),
    "vrp_K3": dict(K=3, feat="vix_rv", window=None, refit=63),
    "refit126_K3": dict(K=3, feat="base", window=None, refit=126),
    "trend_K3": dict(K=3, feat="trend", window=None, refit=63),
    "trend_K2": dict(K=2, feat="trend", window=None, refit=63),
}


def _wf(name, cfg, feat):
    X = features.select(feat, cfg["feat"])
    res = walk_forward(X, K=cfg["K"], first_test=FIRST_TEST, refit_every=cfg["refit"],
                       window=cfg["window"], n_restarts=N_RESTARTS)
    return name, res


def gmm_baseline(X: pd.DataFrame, K=3, refit=63, first_test=FIRST_TEST) -> pd.DataFrame:
    """Same walk-forward protocol but a Gaussian mixture: no Markov persistence."""
    cols, vals = list(X.columns), X.to_numpy()
    start = int(X.index.searchsorted(pd.Timestamp(first_test)))
    rows = []
    for i in range(start, len(X), refit):
        j = min(i + refit, len(X))
        mu, sd = vals[:i].mean(0), vals[:i].std(0) + 1e-12
        g = GaussianMixture(K, covariance_type="full", n_init=5, random_state=0)
        g.fit((vals[:i] - mu) / sd)
        lab = hmm.label_states(g, cols)
        P = g.predict_proba((vals[i:j] - mu) / sd)  # uses only x_t: causal
        rows.append(pd.DataFrame({"p_bull": P[:, lab["bull"]], "p_bear": P[:, lab["bear"]],
                                  "p_hv": P[:, lab["hv"]]}, index=X.index[i:j]))
    return pd.concat(rows)


def vix_rule(df: pd.DataFrame, idx: pd.Index, q=0.75) -> pd.Series:
    """Naive benchmark: long unless VIX is above its own expanding 75th percentile."""
    thr = df["vix"].expanding(250).quantile(q)
    return (df["vix"] <= thr).astype(float).reindex(idx).fillna(1.0)


def get_wf(feat: pd.DataFrame) -> dict:
    """Load cached walk-forward fits; compute (in parallel) any config not cached yet."""
    cache = RES / "wf_cache.pkl"
    wf = pickle.load(open(cache, "rb")) if cache.exists() else {}
    missing = {n: c for n, c in CONFIGS.items() if n not in wf}
    if missing:
        out = Parallel(n_jobs=-1)(delayed(_wf)(n, c, feat) for n, c in missing.items())
        wf.update(dict(out))
        pickle.dump(wf, open(cache, "wb"))
    return wf


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    df = data.load()
    feat = features.build(df)
    ret = df["nifty"].pct_change().reindex(feat.index)
    wf = get_wf(feat)

    main = wf["main_K3"]
    idx = main.probs.index
    bh = ret.reindex(idx)

    # ---- model selection on the pre-test window only (2008-2012) ----
    Xb = features.select(feat, "base")
    tr = Xb[: pd.Timestamp(FIRST_TEST) - pd.Timedelta(days=1)].to_numpy()
    z = (tr - tr.mean(0)) / tr.std(0)
    sel = []
    for K in (2, 3, 4):
        m = hmm.fit_hmm(z, K, n_restarts=15)
        sel.append({"K": K, "loglik": m.train_ll_, "BIC": hmm.bic(m, z)})
    pd.DataFrame(sel).to_csv(RES / "model_selection_pretest.csv", index=False)

    # ---- strategies ----
    sigs, runs = {}, {}
    for v in ("A", "B", "C"):
        sigs[f"HMM-{v}"] = strategy.build_signal(main.probs, ret, v)
    # Variant D (risk sizing) was added AFTER seeing that directional variants A-C lose to
    # buy & hold; it counts as extra trials in the deflated Sharpe and is disclosed in the README.
    sigs["HMM-D (vol target 12%)"] = strategy.build_signal(main.probs, ret, "D", target_vol=0.12)
    sigs["HMM-D (vol target 10%)"] = strategy.build_signal(main.probs, ret, "D", target_vol=0.10)
    sigs["HMM-D (vol target 15%)"] = strategy.build_signal(main.probs, ret, "D", target_vol=0.15)
    sigs["HMM-K2-D (12%)"] = strategy.build_signal(wf["K2"].probs, ret, "D", target_vol=0.12)
    sigs["HMM-refit126-D (12%)"] = strategy.build_signal(wf["refit126_K3"].probs, ret, "D", target_vol=0.12)
    rv21 = (ret.rolling(21).std() * np.sqrt(252)).reindex(idx)
    sigs["RV21 target 12% (no HMM)"] = strategy.hysteresis((0.12 / rv21).clip(0, 1), 0.1)
    vix_ann = (df["vix"] / 100).reindex(idx)
    sigs["VIX target 12% (no HMM)"] = strategy.hysteresis((0.12 / vix_ann).clip(0, 1), 0.1)
    sigs["HMM-K2-B"] = strategy.build_signal(wf["K2"].probs, ret, "B")
    sigs["HMM-roll5y-B"] = strategy.build_signal(wf["roll5y_K3"].probs, ret, "B")
    sigs["HMM-noVIX-B"] = strategy.build_signal(wf["novix_K3"].probs, ret, "B")
    sigs["HMM-VRP-B"] = strategy.build_signal(wf["vrp_K3"].probs, ret, "B")
    sigs["HMM-refit126-B"] = strategy.build_signal(wf["refit126_K3"].probs, ret, "B")
    gm = gmm_baseline(Xb)
    sigs["GMM-B (no Markov)"] = strategy.build_signal(gm, ret, "B")
    sigs["VIX-threshold rule"] = vix_rule(df, idx)
    leaky = full_sample_smoothed(Xb, K=3, n_restarts=N_RESTARTS).reindex(idx)
    sigs["LEAKY full-sample HMM-B"] = strategy.build_signal(leaky, ret, "B")
    sigs["Buy & hold"] = pd.Series(1.0, index=idx)

    for k, s in sigs.items():
        runs[k] = strategy.run(ret, s.reindex(idx), COST_BPS if k != "Buy & hold" else 0.0, CASH)

    rows = {k: metrics.summarize(r["net"], r["held"]) for k, r in runs.items()}
    tab = pd.DataFrame(rows).T
    tab.to_csv(RES / "headline.csv")
    trial_keys = [k for k in rows if k not in ("Buy & hold",) and not k.startswith("LEAKY")]
    n_trials = len(trial_keys)
    trial_sr = [rows[k]["Sharpe"] for k in trial_keys]

    # ---- out-of-sample economics of each filtered regime (next-day return after the close) ----
    nxt = ret.shift(-1).reindex(idx)
    reg = main.probs[["p_bull", "p_bear", "p_hv"]].idxmax(axis=1)
    g = pd.DataFrame({"reg": reg, "nxt": nxt, "vix": df["vix"].reindex(idx),
                      "same_day": ret.reindex(idx)}).dropna()
    cond = g.groupby("reg").agg(days=("nxt", "size"), mean_VIX=("vix", "mean"),
                                same_day_vol=("same_day", lambda x: x.std() * np.sqrt(252)),
                                next_day_ann_ret=("nxt", lambda x: x.mean() * 252))
    cond.to_csv(RES / "regime_conditional_returns.csv")
    print(cond.round(3).to_string())

    # ---- significance vs buy & hold ----
    sig_rows = {}
    for k in sigs:
        if k in ("Buy & hold",):
            continue
        b = metrics.block_bootstrap_dsharpe(runs[k]["net"], runs["Buy & hold"]["net"])
        b["PSR"] = metrics.psr(runs[k]["net"])
        b["DSR"] = metrics.dsr(runs[k]["net"], trial_sr)
        sig_rows[k] = b
    pd.DataFrame(sig_rows).T.to_csv(RES / "significance.csv")

    # ---- cost / cash-rate sensitivity for the headline strategy ----
    sens = []
    for head in ("HMM-B", "HMM-D (vol target 12%)", "HMM-K2-D (12%)", "RV21 target 12% (no HMM)"):
        for c in (0, 10, 20, 40):
            for cr in (0.0, 0.06):
                r = strategy.run(ret, sigs[head], c, cr)["net"]
                bhr = strategy.run(ret, sigs["Buy & hold"], 0, cr)["net"]
                s_ = metrics.summarize(r, rf=cr)
                sens.append({"strategy": head, "cost_bps": c, "cash_rate": cr,
                             "Sharpe": s_["Sharpe"], "CAGR": s_["CAGR"], "MaxDD": s_["MaxDD"],
                             "BH_Sharpe": metrics.sharpe(bhr, cr)})
    pd.DataFrame(sens).to_csv(RES / "cost_sensitivity.csv", index=False)

    # ---- sub-periods ----
    periods = {"2013-2015": ("2013-01-01", "2015-12-31"), "2016-2019": ("2016-01-01", "2019-12-31"),
               "COVID 2020": ("2020-01-01", "2020-12-31"), "2021": ("2021-01-01", "2021-12-31"),
               "Bear 2022": ("2022-01-01", "2022-12-31"), "2023-2026": ("2023-01-01", "2026-12-31")}
    sp = []
    for pn, (a, b) in periods.items():
        for k in ("HMM-B", "HMM-D (vol target 12%)", "RV21 target 12% (no HMM)", "Buy & hold"):
            s = metrics.summarize(runs[k]["net"].loc[a:b])
            sp.append({"period": pn, "strategy": k, "Return": (1 + runs[k]["net"].loc[a:b]).prod() - 1,
                       "Sharpe": s["Sharpe"], "MaxDD": s["MaxDD"]})
    pd.DataFrame(sp).to_csv(RES / "subperiods.csv", index=False)

    # ---- regime diagnostics ----
    rf = main.refits
    last = rf[-1]
    lab = last["labels"]
    order = [lab["bull"], lab["bear"], lab["hv"]]
    names = ["bull", "bear", "high-vol"]
    tm = pd.DataFrame(last["transmat"][np.ix_(order, order)], index=names, columns=names)
    tm.to_csv(RES / "transition_matrix_latest.csv")
    dur = pd.DataFrame([{"date": r["date"], **{n: r["durations"][r["labels"][k]]
                          for n, k in zip(names, ("bull", "bear", "hv"))}} for r in rf])
    dur.to_csv(RES / "durations_by_refit.csv", index=False)
    occ = main.probs.idxmax(axis=1).value_counts(normalize=True)
    occ.to_csv(RES / "regime_occupancy.csv")

    # ---- figures ----
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for k, c in (("Buy & hold", "grey"), ("HMM-D (vol target 12%)", "tab:blue"),
                 ("RV21 target 12% (no HMM)", "tab:green"), ("HMM-B", "tab:purple"),
                 ("LEAKY full-sample HMM-B", "tab:red")):
        ax[0].plot((1 + runs[k]["net"]).cumprod(), label=k, color=c, lw=1.2,
                   ls="--" if k.startswith("LEAKY") else "-")
    ax[0].set_yscale("log")
    ax[0].legend()
    ax[0].set_title("Walk-forward HMM regime strategy vs buy & hold (net of costs)")
    for k, c in (("Buy & hold", "grey"), ("HMM-D (vol target 12%)", "tab:blue")):
        eq = (1 + runs[k]["net"]).cumprod()
        ax[1].plot(eq / eq.cummax() - 1, color=c, lw=1)
    ax[1].set_title("Drawdown")
    fig.tight_layout()
    fig.savefig(FIG / "equity_drawdown.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    px = df["nifty"].reindex(idx)
    ax.plot(px, color="black", lw=0.8)
    ax.set_yscale("log")
    regime = main.probs.idxmax(axis=1)
    cmap = {"p_bull": "#2ca02c", "p_bear": "#d62728", "p_hv": "#ff7f0e"}
    start = idx[0]
    for i in range(1, len(idx) + 1):
        if i == len(idx) or regime.iloc[i] != regime.iloc[i - 1]:
            ax.axvspan(start, idx[i - 1], color=cmap[regime.iloc[i - 1]], alpha=0.18, lw=0)
            if i < len(idx):
                start = idx[i]
    ax.set_title("Nifty 50 with filtered (out-of-sample) regimes: green bull, red bear, orange high-vol")
    fig.tight_layout()
    fig.savefig(FIG / "regimes.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for n in names:
        ax.plot(dur["date"], dur[n].clip(upper=300), label=n)
    ax.set_title("Expected regime duration (trading days) at each walk-forward refit")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "durations.png", dpi=140)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print("N_TRIALS", n_trials)
    print(tab.round(3).to_string())
    print(pd.DataFrame(sig_rows).T.round(3).to_string())
    print(pd.DataFrame(sel).round(1).to_string())
    print(tm.round(3).to_string())
    print(dur[names].describe().round(1).to_string())
    print(occ.round(3).to_string())


if __name__ == "__main__":
    main()
