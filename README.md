# Do hidden-Markov regimes tell us anything about Nifty 50 volatility?

An out-of-sample forecast evaluation of Gaussian HMM regime models against VIX, HAR-RV, EWMA and
GARCH-family forecasts, 2013-2026. Full write-up: [`report/research_note.pdf`](report/research_note.pdf)
(4 pages). The earlier trading-strategy work is in [`docs/trading_application.md`](docs/trading_application.md).

## Answer in one paragraph
**Not much.** Using a leak-free quarterly walk-forward protocol (training from March 2008, 3,411
out-of-sample forecast origins), the HMM is dominated by VIX-based and GJR-GARCH forecasts at 1, 5 and
21 trading days, and is statistically indistinguishable from HAR at 5 and 21 days. In an encompassing
regression the HMM forecast adds **no** incremental information once HAR and VIX are included (all
|t| < 1). A full-sample HMM with smoothed probabilities appears to match the best models, so look-ahead
bias alone would have reversed the conclusion.

## Key results (mean QLIKE, lower is better; Garman-Klass + overnight proxy)

| Model | 1 day | 5 days | 21 days |
|---|---|---|---|
| Naive expanding variance | 0.809 | 0.611 | 0.505 |
| EWMA (0.94) | 0.435 | 0.286 | 0.320 |
| HAR-RV | 0.421 | 0.286 | 0.306 |
| VIX, calibrated | 0.407 | **0.223** | 0.252 |
| GJR-GARCH-t | **0.402** | 0.247 | **0.241** |
| **HMM, 3 states (filtered)** | 0.457 | 0.278 | 0.284 |
| HMM, 3 states, *full-sample smoothed (look-ahead)* | 0.412 | 0.247 | 0.244 |

![qlike](results/figures/v3_qlike.png)

What else the tests show (all in the note and `results/v3_*.csv`):
- **Model Confidence Set (90%) at 5 days:** EGARCH, GARCH, GJR, VIX raw and VIX calibrated. No HMM and no HAR.
- **Calibrated but low-resolution:** the 3-state HMM has Mincer-Zarnowitz slope near 1 at 1 and 5 days,
  but its forecast takes only three levels, so its R-squared is roughly 40-55% of VIX's.
- **Sub-samples:** competitive with GJR before 2020 at 21 days (QLIKE 0.189 vs 0.186), clearly worse in 2020-26
  and in COVID. With squared returns as the proxy the HMM edges HAR at 21 days, so that comparison is proxy-sensitive.
- **Economic value of vol timing:** every dynamic forecaster loses to a static reduction in exposure
  (fee vs static benchmark -51 bps for HAR, -83 bps for the best HMM). The gain over buy-and-hold is a
  level effect from holding less equity, not timing skill.
- **Detection latency:** the HMM stress state flags COVID 5 trading days before the 10% drawdown (about
  the same time as VIX > 25), flags 2022 earlier than VIX, and never labels 2015 or 2018 as high-vol.

## Method in brief
- **Data:** `^NSEI` OHLC and `^INDIAVIX` from Yahoo Finance, 4,585 sessions (2008-03 to 2026-12). Price index, no dividends.
- **Target:** average daily variance over the next h days, from Garman-Klass range variance plus the
  squared overnight gap (robustness: squared returns). No intraday data.
- **Protocol:** all models refit every 63 trading days using data before the block; forecasts at close t use
  data up to t. HAR and VIX-calibration regressions only use rows whose target was observed before the refit.
- **HMM forecast:** mean over j = 1..h of p_t A^j s, using forward-filtered probabilities (never smoothed),
  the fitted transition matrix A and per-state return variances s.
- **Tests:** QLIKE and MSE, Diebold-Mariano (HAC + Harvey-Leybourne-Newbold), Model Confidence Set,
  Mincer-Zarnowitz, encompassing regressions, Fleming-Kirby-Ostdiek performance fees.
- **Engineering:** 16 unit tests (no look-ahead for features, HAR, EWMA and HMM forecasts; QLIKE minimised at truth;
  DM size and power; HMM h-step forecast equals the matrix-power formula; cost and leverage accounting), CI on every push.

## Limitations
Noisy range-based variance proxy rather than intraday realized variance; one market and one major crash;
Gaussian emissions with constant transition probabilities only (Student-t, duration-dependent and
VIX-driven transitions are untested); tests have limited power with overlapping 21-day targets; Yahoo data
only sanity-checked. HMM variants come from earlier rounds and all are reported.

## Reproduce
```bash
make setup test data     # venv, 16 tests, download data
make forecast            # round 3: forecast study -> results/v3_*.csv, figures
make note                # rebuild report/research_note.pdf
make run                 # trading application (rounds 1-2)
```
Pinned versions: `requirements.lock`. Walk-forward fits are cached in `results/` (delete the `.pkl` files to refit).

## Layout
`src/regimes/`: `data.py`, `features.py`, `hmm.py`, `walkforward.py`, `strategy.py`, `metrics.py`, `run.py`,
`experiment2.py`, `experiment3.py`, and `volforecast/` (`realized.py`, `models.py`, `evaluate.py`, `econ_value.py`).
Tests in `tests/`, CI in `.github/workflows/ci.yml`.
