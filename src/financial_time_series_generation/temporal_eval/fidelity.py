"""Temporal and graph-structural fidelity metrics (real vs. synthetic).

All metrics are computed on shape-normalised data (log returns within each
window), so price levels never dominate. Lower |real - synthetic| is better.

* ``w1_returns`` / ``ks_returns``: 1-Wasserstein / KS distance between pooled
  within-window log-return distributions (marginal fidelity).
* ``acf1_r``: mean within-window lag-1 autocorrelation of returns
  (linear temporal dependence; momentum / mean reversion).
* ``acf_abs_r``: mean lag-1..3 autocorrelation of absolute returns
  (volatility clustering, a classic stylized fact [Cont 2001]).
* ``momentum_rate`` / ``vol_expansion_rate``: base rates of the temporal
  task labels.
* ``nvg_degree_l1`` / ``hvg_degree_l1``: L1 distance between the pooled
  degree distributions of the natural / horizontal visibility graphs of real
  and synthetic windows -- i.e. how well the *graph structure* the method is
  built on is reproduced. This is the quantity graph-based generation is
  designed to preserve and that VRP is not designed to preserve.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .tasks import labels, log_returns


def _pool(windows: Dict[str, np.ndarray], max_windows: int, seed: int = 0) -> np.ndarray:
    arr = [np.asarray(w, float) for w in windows.values() if len(w)]
    if not arr:
        return np.empty((0, 0))
    W = np.vstack(arr)
    if max_windows and len(W) > max_windows:
        idx = np.random.default_rng(seed).choice(len(W), max_windows, replace=False)
        W = W[np.sort(idx)]
    return W


def wasserstein_1d(a: np.ndarray, b: np.ndarray, n_q: int = 2001) -> float:
    q = np.linspace(0, 1, n_q)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    ca = np.searchsorted(a, grid, side="right") / len(a)
    cb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


def _acf(x: np.ndarray, lag: int) -> np.ndarray:
    xc = x - x.mean(axis=1, keepdims=True)
    num = (xc[:, lag:] * xc[:, :-lag]).sum(axis=1)
    den = (xc ** 2).sum(axis=1)
    ok = den > 0
    return num[ok] / den[ok]


def visibility_degrees(x: np.ndarray, horizontal: bool = False) -> np.ndarray:
    """Degree sequence of the natural (or horizontal) visibility graph of x."""
    n = len(x)
    deg = np.zeros(n, dtype=int)
    for i in range(n - 1):
        for j in range(i + 1, n):
            if j == i + 1:
                vis = True
            else:
                k = np.arange(i + 1, j)
                if horizontal:
                    vis = bool(np.all(x[k] < min(x[i], x[j])))
                else:
                    vis = bool(np.all(x[k] < x[j] + (x[i] - x[j]) * (j - k) / (j - i)))
            if vis:
                deg[i] += 1
                deg[j] += 1
    return deg


def _degree_hist(W: np.ndarray, horizontal: bool) -> np.ndarray:
    n = W.shape[1]
    h = np.zeros(n, dtype=float)
    for row in W:
        d = visibility_degrees(row, horizontal)
        h += np.bincount(np.minimum(d, n - 1), minlength=n)
    return h / h.sum()


def fidelity_metrics(real: Dict[str, np.ndarray], synth: Dict[str, np.ndarray],
                     max_windows: int = 3000, graph_max_windows: int = 1000, seed: int = 0) -> dict:
    common = [k for k in real if k in synth and len(synth[k])]
    R = _pool({k: real[k] for k in common}, max_windows, seed)
    S = _pool({k: synth[k] for k in common}, max_windows, seed + 1)
    if len(R) == 0 or len(S) == 0:
        return {}
    rr, rs = log_returns(R), log_returns(S)
    out = {
        "w1_returns": wasserstein_1d(rr.ravel(), rs.ravel()),
        "ks_returns": ks_stat(rr.ravel(), rs.ravel()),
    }
    for name, fr, fs in [
        ("acf1_r", _acf(rr, 1), _acf(rs, 1)),
        ("acf_abs_r", np.mean([_acf(np.abs(rr), l).mean() for l in (1, 2, 3)]),
         np.mean([_acf(np.abs(rs), l).mean() for l in (1, 2, 3)])),
    ]:
        vr, vs = float(np.mean(fr)), float(np.mean(fs))
        out[f"{name}_real"], out[f"{name}_synth"], out[f"{name}_absdiff"] = vr, vs, abs(vr - vs)
    for task, key in (("momentum", "momentum_rate"), ("vol_expansion", "vol_expansion_rate")):
        yr, ys = labels(task, R), labels(task, S)
        vr, vs = float(np.nanmean(yr)), float(np.nanmean(ys))
        out[f"{key}_real"], out[f"{key}_synth"], out[f"{key}_absdiff"] = vr, vs, abs(vr - vs)
    Rg, Sg = R[:graph_max_windows], S[:graph_max_windows]
    for horizontal, key in ((False, "nvg_degree_l1"), (True, "hvg_degree_l1")):
        out[key] = float(np.abs(_degree_hist(Rg, horizontal) - _degree_hist(Sg, horizontal)).sum())
    return out
