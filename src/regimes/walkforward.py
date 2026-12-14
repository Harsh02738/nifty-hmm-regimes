"""Walk-forward refitting with causal (filtered) regime probabilities."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .hmm import durations, filtered_probs, fit_hmm, hmm_var_forecast, label_states


@dataclass
class WFResult:
    probs: pd.DataFrame                 # columns p_bull, p_bear, p_hv (filtered)
    refits: list[dict] = field(default_factory=list)


def walk_forward(X: pd.DataFrame, K: int = 3, first_test: str = "2013-01-01",
                 refit_every: int = 63, window: int | None = None,
                 n_restarts: int = 15, seed: int = 0) -> WFResult:
    """At each refit index i the model sees only X[:i] (or the last `window` rows).

    Out-of-sample probabilities for the next `refit_every` days are the forward-algorithm
    filter run from the start of the training sample, so p_t depends on x_1..t only.
    """
    cols = list(X.columns)
    vals = X.to_numpy()
    start = int(X.index.searchsorted(pd.Timestamp(first_test)))
    rows, refits = [], []
    for i in range(start, len(X), refit_every):
        j = min(i + refit_every, len(X))
        lo = 0 if window is None else max(0, i - window)
        train = vals[lo:i]
        mu, sd = train.mean(0), train.std(0) + 1e-12
        model = fit_hmm((train - mu) / sd, K, n_restarts=n_restarts, seed=seed)
        lab = label_states(model, cols)
        P = filtered_probs(model, (vals[lo:j] - mu) / sd)[i - lo:]
        # annualised return volatility of each state, from the training fit (raw state order)
        sig = np.sqrt(np.array([c[0, 0] for c in model.covars_])) * sd[0] * np.sqrt(252)
        var_state = sig**2 / 252.0   # daily return variance of each state (raw order)
        fv = {f"fv{h}": hmm_var_forecast(P, model.transmat_, var_state, h) for h in (1, 5, 21)}
        rows.append(pd.DataFrame({"p_bull": P[:, lab["bull"]], "p_bear": P[:, lab["bear"]],
                                  "p_hv": P[:, lab["hv"]], "exp_vol": P @ sig, **fv},
                                 index=X.index[i:j]))
        if K == 2:  # bear and hv are the same state: don't double count
            rows[-1]["p_bear"] = 0.0
        refits.append({"date": X.index[i], "labels": lab, "state_vol": sig,
                       "transmat": model.transmat_.copy(),
                       "durations": durations(model.transmat_), "ll": model.train_ll_,
                       "means": model.means_ * sd + mu})
    return WFResult(pd.concat(rows), refits)


def full_sample_smoothed(X: pd.DataFrame, K: int = 3, n_restarts: int = 15,
                         seed: int = 0) -> pd.DataFrame:
    """LEAKY benchmark: fit on everything, use smoothed posteriors. Never a valid backtest."""
    cols = list(X.columns)
    vals = X.to_numpy()
    mu, sd = vals.mean(0), vals.std(0) + 1e-12
    model = fit_hmm((vals - mu) / sd, K, n_restarts=n_restarts, seed=seed)
    lab = label_states(model, cols)
    P = model.predict_proba((vals - mu) / sd)
    out = pd.DataFrame({"p_bull": P[:, lab["bull"]], "p_bear": P[:, lab["bear"]],
                        "p_hv": P[:, lab["hv"]]}, index=X.index)
    if K == 2:
        out["p_bear"] = 0.0
    return out


def full_sample_forecasts(X: pd.DataFrame, K: int = 3, n_restarts: int = 15,
                          seed: int = 0) -> pd.DataFrame:
    """LEAKY benchmark for the forecast study: full-sample fit and smoothed posteriors."""
    vals = X.to_numpy()
    mu, sd = vals.mean(0), vals.std(0) + 1e-12
    model = fit_hmm((vals - mu) / sd, K, n_restarts=n_restarts, seed=seed)
    P = model.predict_proba((vals - mu) / sd)
    sig = np.sqrt(np.array([c[0, 0] for c in model.covars_])) * sd[0] * np.sqrt(252)
    var_state = sig**2 / 252.0
    return pd.DataFrame({f"fv{h}": hmm_var_forecast(P, model.transmat_, var_state, h)
                         for h in (1, 5, 21)}, index=X.index)
