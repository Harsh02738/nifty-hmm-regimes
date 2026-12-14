"""Gaussian HMM wrapper: multi-restart fit, deterministic state labelling, causal filtering."""
from __future__ import annotations

import warnings

import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp

from .features import VOL_COLS


def fit_hmm(X: np.ndarray, K: int, n_restarts: int = 15, seed: int = 0,
            n_iter: int = 200) -> GaussianHMM:
    """EM has local optima: keep the restart with the best log-likelihood."""
    best, best_ll = None, -np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(n_restarts):
            m = GaussianHMM(K, covariance_type="full", n_iter=n_iter, tol=1e-4,
                            min_covar=1e-3, random_state=seed + k)
            try:
                m.fit(X)
                ll = m.score(X)
            except Exception:
                continue
            if np.isfinite(ll) and ll > best_ll:
                best, best_ll = m, ll
    if best is None:
        raise RuntimeError("all HMM restarts failed")
    best.train_ll_ = best_ll
    return best


def label_states(model: GaussianHMM, columns: list[str]) -> dict[str, int]:
    """Map economic labels to state indices so identities cannot flip between refits.

    high-vol = state with the highest vol-type feature means;
    bull / bear = higher / lower mean return among the rest.
    With K=2 the stressed state is both 'bear' and 'hv'.
    """
    means = model.means_
    vol_idx = [i for i, c in enumerate(columns) if c in VOL_COLS]
    vol_score = means[:, vol_idx].mean(axis=1)
    ret = means[:, columns.index("ret")]
    K = means.shape[0]
    if K == 2:
        bull = int(np.argmin(vol_score))
        other = 1 - bull
        return {"bull": bull, "bear": other, "hv": other}
    hv = int(np.argmax(vol_score))
    rest = [i for i in range(K) if i != hv]
    bull = max(rest, key=lambda i: ret[i])
    bear = min(rest, key=lambda i: ret[i])
    return {"bull": bull, "bear": bear, "hv": hv}


def filtered_probs(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    """P(s_t | x_1..t) via the forward algorithm (no future information)."""
    logB = model._compute_log_likelihood(X)
    logA = np.log(model.transmat_ + 1e-300)
    alpha = np.log(model.startprob_ + 1e-300) + logB[0]
    alpha -= logsumexp(alpha)
    out = np.empty_like(logB)
    out[0] = np.exp(alpha)
    for t in range(1, len(X)):
        alpha = logsumexp(alpha[:, None] + logA, axis=0) + logB[t]
        alpha -= logsumexp(alpha)
        out[t] = np.exp(alpha)
    return out


def n_params(K: int, d: int) -> int:
    return (K - 1) + K * (K - 1) + K * d + K * d * (d + 1) // 2


def bic(model: GaussianHMM, X: np.ndarray) -> float:
    K, d = model.means_.shape
    return -2 * model.score(X) + n_params(K, d) * np.log(len(X))


def durations(transmat: np.ndarray) -> np.ndarray:
    """Expected sojourn time 1/(1-p_ii) in trading days."""
    return 1.0 / np.clip(1.0 - np.diag(transmat), 1e-9, None)


def stationary(transmat: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(transmat.T)
    s = np.real(v[:, np.argmin(np.abs(w - 1))])
    return s / s.sum()


def var_path(transmat: np.ndarray, var_state: np.ndarray, horizon: int = 21) -> np.ndarray:
    """E[daily variance at t+j | state_t = k] for j = 1..horizon -> array (horizon, K)."""
    A = np.eye(len(var_state))
    rows = []
    for _ in range(horizon):
        A = A @ transmat
        rows.append(A @ var_state)
    return np.array(rows)


def hmm_var_forecast(P: np.ndarray, transmat: np.ndarray, var_state: np.ndarray,
                     h: int) -> np.ndarray:
    """h-day-ahead average daily variance from filtered state probabilities P (T, K):
    mean_{j=1..h} p_t A^j sigma^2."""
    return P @ var_path(transmat, var_state, h).mean(axis=0)
