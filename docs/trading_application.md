# HMM regime detection on Nifty 50, with walk-forward validation

A Gaussian Hidden Markov Model on Nifty 50 returns, realized volatility and India VIX infers
bull / bear / high-vol regimes. The strategy layer is tested **out of sample** with quarterly
refits. Test period: 2013-01 to 2026-12 (about 13.9 years). Training starts 2008-03.

**Short version:** the HMM finds real volatility regimes and the risk-sized strategy roughly
cuts the maximum drawdown by about 44%. It does **not** beat buy-and-hold on Sharpe, and it does **not**
beat a one-line realized-volatility rule. A second round (trend features, leverage, rebound
overlay, locked holdout) did not change that. The sections below show how those conclusions were
reached.

## Results (out of sample, 10 bps per side, cash earns 0%)

| Strategy | Sharpe | CAGR | Vol | Max DD | Exposure |
|---|---|---|---|---|---|
| Buy & hold (Nifty 50 price index) | **0.75** | 11.4% | 16.2% | -38.4% | 100% |
| HMM-D: vol-target 12% using HMM-expected vol (K=3) | 0.64 | 7.0% | 11.6% | **-21.5%** | 83% |
| HMM-K2-D: same, 2 states | 0.71 | 7.5% | 11.1% | -20.1% | 77% |
| *Baseline: 21-day realized-vol target 12% (no HMM)* | 0.71 | 8.0% | 11.9% | -20.3% | 86% |
| *Baseline: VIX-implied vol target 12% (no HMM)* | 0.69 | 6.8% | 10.3% | -18.4% | 76% |
| HMM-B: long/flat scaled by P(bull) - 0.5 P(high-vol) | 0.30 | 2.4% | 9.4% | -22.2% | 59% |
| HMM-A: long only when bull is most probable | 0.28 | 2.2% | 9.7% | -24.0% | 60% |
| GMM-B (same protocol, no Markov structure) | 0.30 | 2.4% | 9.5% | -25.4% | 61% |
| *Leaky: full-sample fit + smoothed posteriors (HMM-B)* | 0.56 | 3.4% | 6.3% | -16.1% | 42% |

![equity](../results/figures/equity_drawdown.png)

### What the numbers say
1. **Drawdown:** HMM-D cuts max drawdown from -38.4% to -21.5% (a 44% reduction), mainly through
   the March 2020 crash (buy & hold -38.4%, HMM-D -20.2% within 2020).
2. **Sharpe:** HMM-D is *below* buy-and-hold (0.64 vs 0.75). The block-bootstrap 95% CI on the
   Sharpe difference is [-0.32, +0.12], so the gap is not statistically distinguishable from zero
   either way. With cash earning 6% (India T-bill proxy), excess-return Sharpe is 0.22 for HMM-D
   vs 0.38 for buy-and-hold.
3. **The HMM adds nothing over a trivial rule.** A 21-day realized-vol target gets Sharpe 0.71
   with no model at all. Regime-aware risk sizing here is essentially volatility timing.
4. **Directional regime trading (A, B) loses badly.** Out of sample, the filtered "bear" and
   "high-vol" states were followed by *higher* next-day returns than "bull" (table below). Nifty
   stress episodes rebounded, so going to cash gave up return.
5. **Look-ahead bias is large.** The same HMM-B signal fitted on the full sample with smoothed
   posteriors shows Sharpe 0.56 and max DD -16.1%, versus 0.30 and -22.2% walk-forward: leakage
   nearly doubles the Sharpe.

## Method
- **Data:** daily `^NSEI` and `^INDIAVIX` from Yahoo Finance, 2008-03-03 to 2026-12-14 (4,585
  sessions after cleaning). Price index, so dividends (~1.2% a year) are excluded for all
  strategies and buy-and-hold alike.
- **Features** (all causal): log return, 10-day realized vol, log VIX, 5-day change in log VIX.
  Standardized with training-window statistics only.
- **Model:** `hmmlearn` Gaussian HMM, full covariance, K=3, best of 10 EM restarts per fit.
  States are labelled after every fit (high-vol = highest vol features; bull / bear = higher /
  lower mean return) so identities cannot flip between refits.
- **Walk-forward:** expanding window, refit every 63 trading days, first test date 2013-01-01.
  Out-of-sample probabilities are **filtered** P(s_t | x_1..t) from the forward algorithm.
  Viterbi and smoothed posteriors are never used in a backtest.
- **Execution:** a signal at the close of day t earns the return of day t+1. Costs are
  charged on every change of held position.
- **Tests** (`make test`): perturbing data after date T leaves every earlier signal unchanged;
  state labels stay consistent across refits; filtered probabilities are causal; the execution
  lag and cost accounting are correct.

## Regime diagnostics (out-of-sample, K=3)

| Filtered regime | Share of days | Mean VIX | Return vol | Next-day return (ann.) |
|---|---|---|---|---|
| bull | 60% | 14.6 | 12.1% | +5.1% |
| bear | 35% | 18.4 | 16.1% | +15.2% |
| high-vol | 5% | 31.7 | 41.3% | +77.3% |

Volatility separates cleanly. Direction does not, and the "bear" state is closer to
"moderate-volatility" than to a true bear market.

Latest fitted transition matrix and durations (63-day refits, 55 refits):

| from \ to | bull | bear | high-vol |
|---|---|---|---|
| bull | 0.982 | 0.018 | 0.000 |
| bear | 0.014 | 0.977 | 0.009 |
| high-vol | 0.000 | 0.022 | 0.978 |

Expected duration (1/(1-p_ii)), median across refits: bull 92 days, bear 46 days, high-vol 49 days.
They drift a lot between refits (bear: 37 to 163 days), so treat them as rough.

![regimes](../results/figures/regimes.png)

## Robustness
`results/headline.csv`, `significance.csv`, `cost_sensitivity.csv`, `subperiods.csv`.
- Rolling 5-year window: Sharpe 0.17 (worse). 126-day refit: 0.43 (better than 63-day, but still
  below buy-and-hold). No-VIX features: 0.38. Adding a VIX-minus-realized-vol feature: 0.31.
- Costs: HMM-D Sharpe is 0.66 at 0 bps, 0.64 at 10, 0.60 at 40. Turnover is low (about 1.6x per year).
- Sub-periods: in COVID 2020 HMM-D returned +8.7% vs +14.9% for buy-and-hold but with a -20% vs
  -38% drawdown. Sharpe is marginally higher in 2020 and 2022, and lower in 2013-15, 2016-19 and 2023-26.

## Round 2: trend features, leverage, rebound overlay, locked holdout
Three ideas were tested under a stricter protocol (`src/regimes/experiment2.py`): momentum and
200-day-distance features (direction-aware states), leverage up to 1.5x (cash 6%, borrowing 7%),
and a post-stress "rebound" overlay (hold at least full exposure after VIX has spiked above 1.4x
its one-year median and then fallen 10% from the peak). A 48-cell grid was tuned **only on 2013-2019**;
the winner was then run once on 2020-2026. Cash earns 6% here, so Sharpe is on excess returns.

![round2](../results/figures/round2_equity.png)

| 2020-2026 holdout | Sharpe | Sortino | Calmar | Max DD | Ulcer | Daily CVaR95 | Up / down capture |
|---|---|---|---|---|---|---|---|
| Locked: 2-state, trend features, 12% target | 0.25 | 0.32 | 0.38 | -22.2% | 0.067 | -1.7% | 0.71 / 0.71 |
| RV21 target 12%, no HMM | 0.27 | 0.37 | 0.43 | -21.2% | 0.081 | -1.9% | 0.84 / 0.85 |
| VIX target 12%, no HMM | 0.24 | 0.33 | 0.45 | -18.2% | 0.067 | -1.6% | 0.68 / 0.68 |
| Buy & hold | **0.38** | **0.45** | 0.31 | -38.4% | 0.081 | -2.7% | 1.00 / 1.00 |

**What the extra ratios show, honestly.** Calmar (0.38 vs 0.31), Ulcer index, tail loss (CVaR) and
max drawdown favour the strategy over buy-and-hold. Sharpe and Sortino do not. Upside and downside
capture are almost equal (0.71 / 0.71), so the strategy mostly runs at about 76% of market
exposure rather than avoiding losses selectively. That is de-risking, not timing skill.

**What the grid showed**
- **Selection was noise:** the rank correlation between 2013-2019 and 2020-2026 Sharpe across the
  48 cells is -0.04. Whatever wins in-sample says nothing about the holdout.
- **Locked config vs no-HMM baselines on the holdout:** Sharpe difference vs RV21 target -0.02
  (95% CI [-0.24, +0.20]); vs buy-and-hold -0.14 (CI [-0.38, +0.11]). Deflated Sharpe over 48 trials: 0.63.
- **Leverage hurt on average** (mean holdout Sharpe 0.29 at 1.0x, 0.25 at 1.5x). With a 12% target
  the cap rarely binds because estimated state volatility is seldom below 12%.
- **Two states beat three** in both periods (mean holdout Sharpe 0.31 vs 0.23).
- **Trend features** helped the 2-state model in 2013-19 (0.31 vs 0.26) but not in 2020-26 (0.29 vs 0.32).
- **Rebound overlay flipped sign:** mean Sharpe 0.22 vs 0.28 without it in 2013-19, 0.32 vs 0.22 in
  2020-26. A sign flip is not evidence of an edge, so it was not selected.

## Honest limitations
- **Variant D was added after seeing the first results.** A, B and C (directional) lost to buy and
  hold, and the regime diagnostic motivated risk sizing. The 12% target was fixed a priori; 10%
  and 15% are reported too. All 17 tried variants enter the deflated Sharpe calculation
  (HMM-D deflated Sharpe 0.87, but this assumes the trials are independent and does not remove
  the post-hoc design choice).
- **K=3 was chosen for interpretability.** BIC on the 2008-2012 training window keeps falling
  at K=4, so the data does not single out three states.
- Single instrument, one market, one 14-year sample dominated by a long bull run. Price
  index, not total return. Gaussian emissions underfit fat tails. Cash earns 0% in the headline
  run (6% sensitivity above). Yahoo data was not cross-checked against NSE files beyond a
  basic sanity pass.
- Not investment advice.

## Reproduce
```bash
make setup && make test && make data && make run
```
Outputs land in `results/` (the walk-forward fits are cached in `results/wf_cache.pkl`; delete it to refit).

## Layout
`src/regimes/`: `data.py`, `features.py`, `hmm.py`, `walkforward.py`, `strategy.py`, `metrics.py`, `run.py`. Tests in `tests/`.
