"""Intraday commodity-futures loader.

Expected input: one CSV per contract (semicolon-separated) with columns
``Date;ConId;Open;Close;High;Low;Volume`` where ``Date`` is a Unix timestamp
in seconds (1-minute bars). This matches the files provided by our industry
partner. **These data are confidential**: they live under
``data/01_raw/futures/`` (git-ignored) and neither the raw nor the generated
synthetic data may be redistributed.
"""

from __future__ import annotations

import glob
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .windows import drop_stale_windows, make_store, slice_series


def load_futures_bars(raw_dir: str, bar_frequency: str = "5min") -> Dict[str, pd.Series]:
    """Read every CSV in ``raw_dir`` and return {series_id: close-price Series}
    resampled to ``bar_frequency`` (last close in each bar; empty bars -- i.e.
    outside trading hours -- are dropped, never forward-filled)."""
    files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(
            f"No futures CSV files found in {raw_dir}. Copy the partner files there "
            f"(e.g. unzip historicaldata.zip -d {raw_dir})."
        )
    out = {}
    for f in files:
        df = pd.read_csv(f, sep=";")
        missing = {"Date", "Close"} - set(df.columns)
        if missing:
            raise ValueError(f"{f}: missing columns {missing}")
        df["ts"] = pd.to_datetime(df["Date"], unit="s", utc=True)
        df = df.drop_duplicates("ts").sort_values("ts").set_index("ts")
        con_id = str(df["ConId"].iloc[0]) if "ConId" in df.columns else os.path.splitext(os.path.basename(f))[0]
        close = df["Close"].astype(float)
        if bar_frequency not in (None, "1min", "raw"):
            close = close.resample(bar_frequency).last().dropna()
        out[f"FUT_{con_id}"] = close
    return out


def futures_window_store(
    raw_dir: str,
    window_size: int,
    bar_frequency: str = "5min",
    session_gap_minutes: float = 30.0,
    max_zero_return_frac: Optional[float] = 0.5,
    aliases: Optional[Dict[str, str]] = None,
) -> dict:
    """Build a window store from the intraday futures files.

    * bars are grouped into trading sessions: a new session starts whenever two
      consecutive bars are more than ``session_gap_minutes`` apart, and windows
      never cross a session boundary (no overnight/weekend jumps inside a window);
    * windows with more than ``max_zero_return_frac`` zero returns (stale,
      illiquid stretches) are discarded.
    """
    bars = load_futures_bars(raw_dir, bar_frequency)
    aliases = aliases or {}
    windows, meta_series = {}, {}
    for sid, close in bars.items():
        gaps = close.index.to_series().diff().dt.total_seconds().div(60).fillna(0).values
        session = np.cumsum(gaps > session_gap_minutes)
        w = slice_series(close.values, window_size, session)
        n_before = len(w)
        w = drop_stale_windows(w, max_zero_return_frac)
        name = aliases.get(sid, sid)
        windows[name] = w
        meta_series[name] = {
            "n_bars": int(len(close)),
            "n_sessions": int(session.max() + 1) if len(session) else 0,
            "n_windows": int(len(w)),
            "n_windows_dropped_stale": int(n_before - len(w)),
            "start": str(close.index.min()),
            "end": str(close.index.max()),
        }
    return make_store(
        f"futures_{bar_frequency}",
        window_size,
        windows,
        {"source": "partner_futures", "asset_class": "commodity_futures", "frequency": bar_frequency,
         "series": meta_series},
    )
