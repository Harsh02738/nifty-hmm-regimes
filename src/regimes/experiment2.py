"""Round 2: trend features + leverage + post-stress rebound overlay, with a locked holdout.

Protocol (fixed before looking at the holdout):
  * Walk-forward regime probabilities are out of sample from 2013 onward (already leak-free).
  * Strategy choices (feature set, K, leverage cap, vol target, rebound overlay) are selected
    ONLY on 2013-2019 by excess-return Sharpe at a 6% cash rate (7% borrowing).
  * The selected configuration is then evaluated once on 2020-2026.
  * Every grid cell counts as a trial in the deflated Sharpe.
Run: PYTHONPATH=src python -m regimes.experiment2
"""
from __future__ import annotations

import itertools
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from . import data, features, metrics, strategy  # noqa: E402
from .run import FIG, RES, get_wf  # noqa: E402

warnings.filterwarnings("ignore")
DEV = ("2013-01-01", "2019-12-31")
HOLD = ("2020-01-01", "2026-12-31")
CASH = 0.06
COST_BPS = 10.0
PROB_SETS = {"K3-base": "main_K3", "K3-trend": "trend_K3", "K2-base": "K2", "K2-trend": "trend_K2"}
CAPS = (1.0, 1.25, 1.5)
TVS = (0.12, 0.15)
REBOUND = (None, 1.0)


def sharpe_in(r: pd.Series, span) -> float:
    return metrics.sharpe(r.loc[span[0]:span[1]], rf=CASH)


def main():
    df = data.load()
    feat = features.build(df)
    wf = get_wf(feat)
    ret = df["nifty"].pct_change()
    idx = wf["main_K3"].probs.index
    for k in PROB_SETS.values():
        idx = idx.intersection(wf[k].probs.index)
    ret_i = ret.reindex(idx)
    vix = df["vix"]
    flag = strategy.rebound_flag(vix).reindex(idx).fillna(0.0)
    bh = strategy.run(ret_i, pd.Series(1.0, index=idx), 0.0, CASH)["net"]

    def make_signal(pset, cap, tv, rb):
        p = wf[PROB_SETS[pset]].probs.reindex(idx)
        sig = strategy.build_signal(p, ret, "D", target_vol=tv, cap=cap)
        if rb is not None:
            sig = strategy.apply_rebound(sig, flag, rb)
        return sig

    rows, runs = [], {}
    for pset, cap, tv, rb in itertools.product(PROB_SETS, CAPS, TVS, REBOUND):
        sig = make_signal(pset, cap, tv, rb)
        r = strategy.run(ret_i, sig, COST_BPS, CASH)
        key = f"{pset}|cap{cap}|tv{int(tv*100)}|rb{'off' if rb is None else rb}"
        runs[key] = r
        n = r["net"]
        rows.append({"cfg": key, "set": pset, "cap": cap, "tv": tv, "rebound": rb is not None,
                     "dev_sharpe": sharpe_in(n, DEV), "hold_sharpe": sharpe_in(n, HOLD),
                     "full_sharpe": metrics.sharpe(n, CASH),
                     "dev_maxdd": metrics.max_drawdown(n.loc[DEV[0]:DEV[1]])[0],
                     "hold_maxdd": metrics.max_drawdown(n.loc[HOLD[0]:HOLD[1]])[0]})
    grid = pd.DataFrame(rows).sort_values("dev_sharpe", ascending=False)
    grid.to_csv(RES / "v2_grid.csv", index=False)
    rho, pval = spearmanr(grid["dev_sharpe"], grid["hold_sharpe"])
    locked = grid.iloc[0]["cfg"]
    lp = grid.iloc[0]
    print(f"{len(grid)} trials. dev->holdout Sharpe rank correlation: rho={rho:.2f} (p={pval:.2f})")
    print("LOCKED (best on 2013-2019 only):", locked)
    print(grid.head(8)[["cfg", "dev_sharpe", "hold_sharpe", "dev_maxdd", "hold_maxdd"]].round(3).to_string())

    # ---- no-HMM baselines with the SAME cap / target / overlay as the locked config ----
    cap, tv, rb = lp["cap"], lp["tv"], (1.0 if lp["rebound"] else None)
    rv21 = (ret.rolling(21).std() * np.sqrt(252))
    base_sigs = {
        "RV21 target (no HMM)": strategy.hysteresis((tv / rv21).clip(0, cap).reindex(idx), 0.1),
        "VIX target (no HMM)": strategy.hysteresis((tv / (vix / 100)).clip(0, cap).reindex(idx), 0.1),
        "200d-trend x RV21 (no HMM)": strategy.trend_filter_baseline(df["nifty"], ret, tv, cap).reindex(idx),
    }
    if rb is not None:
        base_sigs = {k: strategy.apply_rebound(v, flag, rb) for k, v in base_sigs.items()}
    final = {"LOCKED HMM strategy": runs[locked]}
    for k, s in base_sigs.items():
        final[k] = strategy.run(ret_i, s, COST_BPS, CASH)
    ref = "K3-base|cap1.0|tv12|rboff"
    final["Round-1 HMM-D (cap 1.0, K3-base)"] = runs[ref]
    final["Buy & hold"] = strategy.run(ret_i, pd.Series(1.0, index=idx), 0.0, CASH)

    out = []
    for span_name, span in (("dev 2013-19", DEV), ("HOLDOUT 2020-26", HOLD), ("full 2013-26", (idx[0], idx[-1]))):
        b = final["Buy & hold"]["net"].loc[span[0]:span[1]]
        for name, r in final.items():
            n = r["net"].loc[span[0]:span[1]]
            row = {"period": span_name, "strategy": name, **metrics.summarize(
                n, r["held"].loc[span[0]:span[1]], rf=CASH), **metrics.extended(n, b)}
            out.append(row)
    panel = pd.DataFrame(out)
    panel.to_csv(RES / "v2_final_panel.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["strategy", "CAGR", "Vol", "Sharpe", "Sortino", "Calmar", "MaxDD", "Ulcer_index",
            "Martin(CAGR/Ulcer)", "CVaR95_daily", "Omega(0)", "Upside_capture", "Downside_capture",
            "Exposure"]
    for per in ("dev 2013-19", "HOLDOUT 2020-26", "full 2013-26"):
        print("\n==", per)
        print(panel[panel.period == per][cols].round(3).to_string(index=False))

    # ---- significance on the holdout, vs buy & hold and vs the best no-HMM baseline ----
    h0, h1 = HOLD
    a = final["LOCKED HMM strategy"]["net"].loc[h0:h1]
    sig_rows = {}
    for name in ("Buy & hold", "RV21 target (no HMM)", "VIX target (no HMM)", "200d-trend x RV21 (no HMM)"):
        bb = final[name]["net"].loc[h0:h1]
        res = metrics.block_bootstrap_dsharpe(a - CASH / 252, bb - CASH / 252)
        sig_rows[f"locked vs {name}"] = res
    trial_sr = grid["dev_sharpe"].tolist()
    print("\nHoldout significance (excess returns):")
    print(pd.DataFrame(sig_rows).T.round(3).to_string())
    print("PSR(holdout, SR>0): %.3f   DSR over %d trials: %.3f" % (
        metrics.psr(a - CASH / 252), len(trial_sr), metrics.dsr(a - CASH / 252, trial_sr)))
    print("rebound-on days  dev: %d  holdout: %d" % (flag.loc[DEV[0]:DEV[1]].sum(), flag.loc[HOLD[0]:HOLD[1]].sum()))
    pd.DataFrame(sig_rows).T.to_csv(RES / "v2_holdout_significance.csv")

    # ---- figure ----
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for name, c in (("Buy & hold", "grey"), ("LOCKED HMM strategy", "tab:blue"),
                    ("RV21 target (no HMM)", "tab:green"), ("Round-1 HMM-D (cap 1.0, K3-base)", "tab:orange")):
        eq = (1 + final[name]["net"]).cumprod()
        ax[0].plot(eq, label=name, color=c, lw=1.2)
        if name in ("Buy & hold", "LOCKED HMM strategy"):
            ax[1].plot(eq / eq.cummax() - 1, color=c, lw=1)
    ax[0].axvline(pd.Timestamp(HOLD[0]), color="k", ls=":", lw=1)
    ax[0].text(pd.Timestamp(HOLD[0]), ax[0].get_ylim()[0], " holdout starts", va="bottom", fontsize=8)
    ax[0].set_yscale("log")
    ax[0].legend()
    ax[0].set_title(f"Round 2: locked config {locked} (cash 6%, borrow 7%, 10 bps)")
    ax[1].set_title("Drawdown")
    fig.tight_layout()
    fig.savefig(FIG / "round2_equity.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
