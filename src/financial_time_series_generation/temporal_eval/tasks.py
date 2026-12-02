"""Downstream tasks whose labels depend on temporal order.

For a window ``x_1..x_n`` with horizon ``h`` the classifier only sees the
*prefix* ``x_1..x_{n-h}`` (through scale-free features computed on log
returns) and must predict a property of the *suffix* ``x_{n-h}..x_n``.
Labels are always computed from the window itself -- for synthetic windows
from the synthetic window -- so a generator can only support a task if the
prefix->suffix regularity is present in what it generates (TSTR protocol).

Tasks (pattern families suggested by our industry partner):

direction        next-step up/down (the original task, h = 1) -- reference.
momentum         1a short-term momentum persistence: does the sign of the
                 return over the next h steps equal the sign of the return
                 over the last h steps of the prefix?
acceleration     1c/1d acceleration vs. deceleration: is the OLS slope of log
                 price over the suffix larger, *in the direction of the
                 current trend*, than the slope over the last h prefix steps?
vol_expansion    2b/2c volatility expansion vs. contraction: is realized
                 volatility over the suffix higher than over the last h prefix
                 steps?
vol_clustering   2a volatility clustering / regime: is suffix realized
                 volatility above the series' median (computed on the *real
                 training* windows of that series)? Predictable from the prefix
                 only if high-volatility periods follow high-volatility periods.

Order-destroying baselines (VRP, return shuffle) keep the marginal
distribution of a window but not these prefix->suffix dependencies, so these
tasks directly probe the reviewer's question of whether a generator encodes
temporal structure that matters.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

TASKS = ("direction", "momentum", "acceleration", "vol_expansion", "vol_clustering")


def horizon_for(task: str, window_size: int) -> int:
    if task == "direction":
        return 1
    return max(3, window_size // 4)  # 5 for w=20, 15 for w=60


# --------------------------------------------------------------------------- returns

def log_returns(windows: np.ndarray) -> np.ndarray:
    """Per-window returns. Log returns when the window is strictly positive
    (all prices); otherwise scale-normalised differences (some deep generators
    can emit non-positive values)."""
    windows = np.asarray(windows, dtype=np.float64)
    out = np.empty((windows.shape[0], windows.shape[1] - 1))
    pos = (windows > 0).all(axis=1)
    if pos.any():
        out[pos] = np.diff(np.log(windows[pos]), axis=1)
    if (~pos).any():
        w = windows[~pos]
        scale = np.abs(w).mean(axis=1, keepdims=True) + 1e-12
        out[~pos] = np.diff(w, axis=1) / scale
    return out


def _ols_slope(y: np.ndarray) -> np.ndarray:
    """Row-wise OLS slope of y (n_rows, m) against 0..m-1."""
    m = y.shape[1]
    t = np.arange(m) - (m - 1) / 2.0
    return (y * t).sum(axis=1) / (t ** 2).sum()


def _rv(r: np.ndarray) -> np.ndarray:
    return np.sqrt((r ** 2).mean(axis=1))


# --------------------------------------------------------------------------- labels

def labels(task: str, windows: np.ndarray, vol_threshold: Optional[np.ndarray] = None) -> np.ndarray:
    """Return float labels in {0, 1} or NaN (undefined / tie -> excluded).

    ``vol_threshold`` (one value per window) is required for vol_clustering.
    """
    n = windows.shape[1]
    h = horizon_for(task, n)
    r = log_returns(windows)
    r_pre, r_suf = r[:, : n - h - 1], r[:, n - h - 1:]
    y = np.full(len(windows), np.nan)

    if task == "direction":
        d = r_suf[:, -1]
        y[d > 0] = 1.0
        y[d < 0] = 0.0
    elif task == "momentum":
        past = r_pre[:, -h:].sum(axis=1)
        fut = r_suf.sum(axis=1)
        ok = (past != 0) & (fut != 0)
        y[ok] = (np.sign(past[ok]) == np.sign(fut[ok])).astype(float)
    elif task == "acceleration":
        lp = np.log(np.clip(windows, 1e-12, None)) if (windows > 0).all() else np.cumsum(
            np.concatenate([np.zeros((len(windows), 1)), r], axis=1), axis=1)
        s_past = _ols_slope(lp[:, n - 2 * h - 1: n - h])  # last h+1 prefix points
        s_fut = _ols_slope(lp[:, n - h - 1:])             # h+1 suffix points
        d = np.sign(s_past) * (s_fut - s_past)
        ok = (s_past != 0) & (d != 0)
        y[ok] = (d[ok] > 0).astype(float)
    elif task == "vol_expansion":
        a, b = _rv(r_pre[:, -h:]), _rv(r_suf)
        ok = a != b
        y[ok] = (b[ok] > a[ok]).astype(float)
    elif task == "vol_clustering":
        if vol_threshold is None:
            raise ValueError("vol_clustering needs a per-window volatility threshold")
        b = _rv(r_suf)
        ok = b != vol_threshold
        y[ok] = (b[ok] > vol_threshold[ok]).astype(float)
    else:
        raise ValueError(f"unknown task {task}")
    return y


def suffix_rv(windows: np.ndarray, task_window_size: int) -> np.ndarray:
    h = horizon_for("vol_clustering", task_window_size)
    r = log_returns(windows)
    return _rv(r[:, task_window_size - h - 1:])


# --------------------------------------------------------------------------- features

FEATURE_NAMES = [
    "roc_1", "roc_3", "roc_5", "roc_all", "slope_all", "slope_last5", "ma_slope", "curvature",
    "rv_all", "rv_last5", "rv_first_half", "rv_ratio", "mean_abs_r", "max_abs_r",
    "acf1_r", "acf1_abs_r", "skew", "kurt", "up_frac", "zero_frac", "rsi", "max_drawdown",
    "range_rel", "pos_in_range",
]


def _rowwise_acf1(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=1, keepdims=True)
    num = (xc[:, 1:] * xc[:, :-1]).sum(axis=1)
    den = (xc ** 2).sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def features(windows: np.ndarray, task: str) -> np.ndarray:
    """Scale-free features of the prefix (first n-h prices) of every window.
    Scale-free (log-return based) so that assets with very different price
    levels can be pooled in one classifier."""
    n = windows.shape[1]
    h = horizon_for(task, n)
    pre = windows[:, : n - h]
    r = log_returns(pre)                              # (N, m)
    m = r.shape[1]
    lp = np.concatenate([np.zeros((len(r), 1)), np.cumsum(r, axis=1)], axis=1)  # log price rel. to start

    def roc(k):
        k = min(k, m)
        return r[:, -k:].sum(axis=1)

    k5 = min(5, m)
    t = np.linspace(-1, 1, lp.shape[1])
    curv = np.polyfit(t, lp.T, 2)[0] if lp.shape[1] >= 3 else np.zeros(len(r))
    ma = np.array([np.convolve(row, np.ones(3) / 3, mode="valid") for row in lp]) if lp.shape[1] >= 4 else lp
    ma_slope = ma[:, -1] - ma[:, -2] if ma.shape[1] >= 2 else np.zeros(len(r))
    rv_all = _rv(r)
    rv5 = _rv(r[:, -k5:])
    rv_half = _rv(r[:, : max(1, m // 2)])
    absr = np.abs(r)
    sd = r.std(axis=1)
    sd_safe = np.where(sd > 0, sd, 1.0)
    z = (r - r.mean(axis=1, keepdims=True)) / sd_safe[:, None]
    skew = np.where(sd > 0, (z ** 3).mean(axis=1), 0.0)
    kurt = np.where(sd > 0, (z ** 4).mean(axis=1) - 3.0, 0.0)
    gains = np.clip(r, 0, None).mean(axis=1)
    losses = np.clip(-r, 0, None).mean(axis=1)
    rsi = np.where(losses > 0, 100 - 100 / (1 + gains / np.where(losses > 0, losses, 1)), 100.0)
    rsi = np.where((gains == 0) & (losses == 0), 50.0, rsi)
    running_max = np.maximum.accumulate(lp, axis=1)
    mdd = (lp - running_max).min(axis=1)
    rng = lp.max(axis=1) - lp.min(axis=1)
    pos = np.where(rng > 0, (lp[:, -1] - lp.min(axis=1)) / np.where(rng > 0, rng, 1), 0.5)

    F = np.column_stack([
        roc(1), roc(3), roc(5), roc(m), _ols_slope(lp), _ols_slope(lp[:, -(k5 + 1):]), ma_slope, curv,
        rv_all, rv5, rv_half, np.where(rv_all > 0, rv5 / np.where(rv_all > 0, rv_all, 1), 1.0),
        absr.mean(axis=1), absr.max(axis=1),
        _rowwise_acf1(r), _rowwise_acf1(absr), skew, kurt,
        (r > 0).mean(axis=1), (r == 0).mean(axis=1), rsi, mdd, rng, pos,
    ])
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def build_task_dataset(
    task: str,
    windows_by_series: Dict[str, np.ndarray],
    vol_thresholds: Optional[Dict[str, float]] = None,
):
    """Stack windows of all series -> (X, y, series_index). Windows with an
    undefined label are dropped."""
    X_parts, y_parts, s_parts = [], [], []
    for sid, w in windows_by_series.items():
        if len(w) == 0:
            continue
        w = np.asarray(w, dtype=np.float64)
        thr = None
        if task == "vol_clustering":
            if not vol_thresholds or sid not in vol_thresholds:
                continue
            thr = np.full(len(w), vol_thresholds[sid])
        y = labels(task, w, thr)
        ok = np.isfinite(y)
        if not ok.any():
            continue
        X_parts.append(features(w[ok], task))
        y_parts.append(y[ok])
        s_parts.append(np.array([sid] * int(ok.sum()), dtype=object))
    if not X_parts:
        return np.empty((0, len(FEATURE_NAMES))), np.empty(0), np.empty(0, dtype=object)
    return np.vstack(X_parts), np.concatenate(y_parts), np.concatenate(s_parts)


def vol_thresholds_from(real_train_windows: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Per-series median suffix realized volatility on REAL TRAINING windows."""
    out = {}
    for sid, w in real_train_windows.items():
        if len(w) == 0:
            continue
        out[sid] = float(np.median(suffix_rv(np.asarray(w, float), w.shape[1])))
    return out
