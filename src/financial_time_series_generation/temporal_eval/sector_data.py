"""Daily equities from non-financial sectors (Yahoo Finance).

Tickers come from the same ``data/01_raw/tickers.xlsx`` universe used for the
Financials dataset (sheet ``Stock``), restricted to US primary listings
(NYSE ``NYQ`` / Nasdaq ``NMS``) and grouped into sectors via the
``Category Name`` column.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .windows import make_store, slice_series

DEFAULT_SECTORS: Dict[str, List[str]] = {
    "Technology": [
        "Application Software", "Business Software & Services", "Communication Equipment",
        "Diversified Electronics", "Information Technology Services", "Internet Information Providers",
        "Semiconductor Equipment & Materials", "Semiconductor - Specialized", "Semiconductor - Broad Line",
        "Semiconductor - Integrated Circuits", "Scientific & Technical Instruments",
    ],
    "Healthcare": [
        "Biotechnology", "Medical Appliances & Equipment", "Medical Instruments & Supplies",
        "Medical Laboratories & Research", "Drugs - Generic", "Drug Manufacturers - Major",
        "Drug Manufacturers - Other", "Health Care Plans", "Hospitals",
    ],
    "Energy": [
        "Independent Oil & Gas", "Oil & Gas Pipelines", "Oil & Gas Equipment & Services",
        "Oil & Gas Drilling & Exploration", "Oil & Gas Refining & Marketing", "Major Integrated Oil & Gas",
    ],
    "Utilities": [
        "Electric Utilities", "Diversified Utilities", "Gas Utilities", "Water Utilities",
        "Foreign Utilities",
    ],
}


def select_sector_tickers(
    tickers_xlsx: str,
    sectors: Optional[Dict[str, List[str]]] = None,
    max_per_sector: int = 100,
    countries: tuple = ("USA",),
    exchanges: tuple = ("NYQ", "NMS"),
    sheet_name: str = "Stock",
) -> pd.DataFrame:
    """Return a DataFrame [Ticker, Sector, Category Name] (deterministic order:
    the order in which tickers appear in the sheet)."""
    sectors = sectors or DEFAULT_SECTORS
    df = pd.read_excel(tickers_xlsx, sheet_name=sheet_name, engine="openpyxl")
    df = df[df["Country"].isin(countries) & df["Exchange"].isin(exchanges)].copy()
    df["Ticker"] = df["Ticker"].astype(str).str.strip()
    rows = []
    for sector, cats in sectors.items():
        sub = df[df["Category Name"].isin(cats)].drop_duplicates("Ticker").head(max_per_sector)
        rows.append(sub.assign(Sector=sector)[["Ticker", "Sector", "Category Name"]])
    return pd.concat(rows, ignore_index=True)


def fetch_sector_prices(
    ticker_table: pd.DataFrame,
    cache_path: str = "data/02_intermediate/sector_prices.csv",
    period: str = "10y",
    batch_size: int = 50,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download daily (unadjusted) close prices for every ticker in
    ``ticker_table`` from Yahoo Finance, in batches, and cache them as a wide
    CSV (Date x Ticker). If the cache exists and ``refresh`` is False the
    download is skipped, so re-running the pipeline never re-fetches."""
    if os.path.exists(cache_path) and not refresh:
        print(f"[sector_data] using cached prices: {cache_path}")
        return pd.read_csv(cache_path, parse_dates=["Date"])

    import yfinance as yf  # imported lazily: only needed when fetching

    tickers = ticker_table["Ticker"].tolist()
    frames = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        print(f"[sector_data] downloading {i + 1}-{i + len(batch)} / {len(tickers)}")
        for attempt in range(3):
            try:
                data = yf.download(batch, period=period, auto_adjust=False, progress=False,
                                   group_by="column", threads=True)
                break
            except Exception as e:  # network hiccups / rate limits
                print(f"[sector_data] retry {attempt + 1}: {e}")
                time.sleep(5 * (attempt + 1))
        else:
            continue
        if data is None or data.empty:
            continue
        close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]].rename(columns={"Close": batch[0]})
        frames.append(close)
    if not frames:
        raise RuntimeError("No sector prices could be downloaded.")
    wide = pd.concat(frames, axis=1)
    wide = wide.loc[:, ~wide.columns.duplicated()]
    wide.index.name = "Date"
    wide = wide.reset_index()
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    wide.to_csv(cache_path, index=False)
    return wide


def sector_window_stores(
    prices: pd.DataFrame,
    ticker_table: pd.DataFrame,
    window_size: int,
    min_windows: int = 20,
) -> Dict[str, dict]:
    """One window store per sector. Each ticker's own trading history is cut
    into non-overlapping NaN-free windows (no forward filling across missing
    days, so delisted / pre-IPO periods simply contribute no windows)."""
    prices = prices.sort_values("Date")
    stores = {}
    for sector, sub in ticker_table.groupby("Sector", sort=False):
        windows = {}
        for t in sub["Ticker"]:
            if t not in prices.columns:
                continue
            s = prices[t].astype(float).values
            valid = np.isfinite(s)
            if valid.sum() < window_size * min_windows:
                continue
            # contiguous valid stretches act as segments -> windows never span a gap
            seg = np.cumsum(~valid)
            w = slice_series(np.where(valid, s, np.nan), window_size, seg)
            if len(w) >= min_windows:
                windows[t] = w
        stores[sector] = make_store(
            f"sector_{sector}", window_size, windows,
            {"source": "yahoo_finance", "asset_class": "equity", "sector": sector, "frequency": "1d"},
        )
    return stores
