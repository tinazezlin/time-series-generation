"""Window-store helpers shared by all temporal-evaluation datasets."""

from __future__ import annotations

import ast
import json
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd


def make_store(name: str, window_size: int, windows: Dict[str, np.ndarray], meta: Optional[dict] = None) -> dict:
    windows = {k: np.asarray(v, dtype=np.float64) for k, v in windows.items() if len(v) > 0}
    return {
        "name": name,
        "window_size": int(window_size),
        "windows": windows,
        "meta": dict(meta or {}),
    }


def store_summary(store: dict) -> dict:
    n = {k: len(v) for k, v in store["windows"].items()}
    return {
        "name": store["name"],
        "window_size": store["window_size"],
        "n_series": len(n),
        "n_windows": int(sum(n.values())),
        "min_windows_per_series": int(min(n.values())) if n else 0,
        "max_windows_per_series": int(max(n.values())) if n else 0,
    }


def slice_series(values: np.ndarray, window_size: int, segment_ids: Optional[np.ndarray] = None) -> np.ndarray:
    """Cut a 1-D series into non-overlapping, NaN-free windows.

    If ``segment_ids`` is given (e.g. trading-session ids for intraday data),
    windows never straddle two segments, so overnight / weekend gaps are never
    inside a window.
    """
    values = np.asarray(values, dtype=np.float64)
    if segment_ids is None:
        segment_ids = np.zeros(len(values), dtype=int)
    out = []
    # contiguous runs of the same segment id
    boundaries = np.flatnonzero(np.diff(segment_ids)) + 1
    for seg in np.split(np.arange(len(values)), boundaries):
        v = values[seg]
        for start in range(0, len(v) - window_size + 1, window_size):
            w = v[start:start + window_size]
            if np.isfinite(w).all() and (w > 0).all():
                out.append(w)
    if not out:
        return np.empty((0, window_size))
    return np.vstack(out)


def drop_stale_windows(windows: np.ndarray, max_zero_return_frac: float) -> np.ndarray:
    """Remove windows whose fraction of zero returns exceeds the threshold
    (illiquid intraday bars where the price does not move)."""
    if len(windows) == 0 or max_zero_return_frac is None or max_zero_return_frac >= 1:
        return windows
    zero_frac = (np.diff(windows, axis=1) == 0).mean(axis=1)
    return windows[zero_frac <= max_zero_return_frac]


def _parse_cell(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except (TypeError, json.JSONDecodeError):
            try:
                return ast.literal_eval(x.replace("nan", "None"))
            except (ValueError, SyntaxError):
                return None
    return x


def from_sliced_dataframe(
    sliced: pd.DataFrame,
    window_size: int,
    name: str,
    ticker_filter: Optional[Iterable[str]] = None,
    max_series: Optional[int] = None,
    min_windows: int = 10,
) -> dict:
    """Convert the project's existing ``sliced_data_{w}`` DataFrame (rows =
    consecutive non-overlapping windows, columns = tickers) into a window store.
    Windows containing NaN/None (pre-listing / delisted periods) are dropped."""
    cols = [c for c in sliced.columns if c not in ("Date", "Date_Sequence")]
    if ticker_filter is not None:
        keep = set(ticker_filter)
        cols = [c for c in cols if c in keep]
    windows = {}
    for c in cols:
        rows = []
        for cell in sliced[c].tolist():
            seq = _parse_cell(cell)
            if seq is None or not isinstance(seq, (list, tuple, np.ndarray)):
                continue
            try:
                arr = np.asarray([np.nan if v is None else v for v in seq], dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if arr.shape == (window_size,) and np.isfinite(arr).all() and (arr > 0).all():
                rows.append(arr)
        if len(rows) >= min_windows:
            windows[c] = np.vstack(rows)
        if max_series and len(windows) >= max_series:
            break
    return make_store(name, window_size, windows, {"source": "sliced_data", "asset_class": "equity", "frequency": "1d"})


def chronological_split(store: dict, train_frac: float = 0.7, val_frac: float = 0.1, min_windows: int = 10) -> dict:
    """Per-series chronological split into train / val / test window stores.

    The earliest ``train_frac`` of each series' windows go to train, the next
    ``val_frac`` to validation and the most recent remainder to test, so the
    test period is strictly later than anything a generator or classifier
    sees. Series with fewer than ``min_windows`` windows are dropped."""
    parts = {"train": {}, "val": {}, "test": {}}
    for sid, w in store["windows"].items():
        n = len(w)
        if n < min_windows:
            continue
        n_tr = int(np.floor(train_frac * n))
        n_va = max(1, int(np.floor(val_frac * n)))
        if n_tr < 2 or n - n_tr - n_va < 1:
            continue
        parts["train"][sid] = w[:n_tr]
        parts["val"][sid] = w[n_tr:n_tr + n_va]
        parts["test"][sid] = w[n_tr + n_va:]
    return {
        k: make_store(f"{store['name']}_{k}", store["window_size"], v, store["meta"]) for k, v in parts.items()
    }
