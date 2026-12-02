"""Kedro nodes for the temporal-structure evaluation (3rd revision round)."""

from __future__ import annotations

import json
import os
from typing import Dict

import pandas as pd

from financial_time_series_generation.temporal_eval.evaluate import run_temporal_evaluation
from financial_time_series_generation.temporal_eval.futures_data import futures_window_store
from financial_time_series_generation.temporal_eval.report import write_report
from financial_time_series_generation.temporal_eval.sector_data import (
    fetch_sector_prices, sector_window_stores, select_sector_tickers)
from financial_time_series_generation.temporal_eval.windows import from_sliced_dataframe


# Kedro saves node outputs as CSV; an empty frame would not reload, so disabled
# families return a one-row marker instead.
_DISABLED = pd.DataFrame({"status": ["disabled_or_empty"]})


def _eval_cfg(params: dict) -> dict:
    return dict(params.get("evaluation", {}))


def _run_all(stores, params) -> pd.DataFrame:
    cfg = _eval_cfg(params)
    frames = [run_temporal_evaluation(s, cfg) for s in stores if s["windows"]]
    return pd.concat(frames, ignore_index=True) if frames else _DISABLED


def evaluate_financials(sliced_data_20: pd.DataFrame, sliced_data_60: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Original dataset (daily Financials equities) under the new temporal tasks."""
    p = params.get("financials", {})
    if not p.get("enabled", True):
        return _DISABLED
    tickers = None
    if p.get("ticker_file"):
        with open(p["ticker_file"]) as f:
            tickers = [l.strip() for l in f if l.strip()]
    stores = []
    for w, df in ((20, sliced_data_20), (60, sliced_data_60)):
        if w in p.get("window_sizes", [20, 60]):
            stores.append(from_sliced_dataframe(df.copy(), w, "financials_daily", tickers, p.get("max_series")))
    return _run_all(stores, params)


def evaluate_sectors(params: dict) -> pd.DataFrame:
    """Daily equities from non-financial sectors (one store per sector)."""
    p = params.get("sectors", {})
    if not p.get("enabled", True):
        return _DISABLED
    table = select_sector_tickers(p.get("tickers_xlsx", "data/01_raw/tickers.xlsx"), p.get("sector_categories"),
                                  p.get("max_per_sector", 100))
    os.makedirs("data/02_intermediate", exist_ok=True)
    table.to_csv("data/02_intermediate/sector_tickers.csv", index=False)
    prices = fetch_sector_prices(table, p.get("cache_path", "data/02_intermediate/sector_prices.csv"),
                                 p.get("period", "10y"), refresh=p.get("refresh", False))
    stores = []
    for w in p.get("window_sizes", [20, 60]):
        stores.extend(sector_window_stores(prices, table, w).values())
    return _run_all(stores, params)


def evaluate_futures(params: dict) -> pd.DataFrame:
    """Intraday commodity futures (confidential partner data)."""
    p = params.get("futures", {})
    if not p.get("enabled", True):
        return _DISABLED
    stores = []
    for freq in p.get("bar_frequencies", ["5min"]):
        for w in p.get("window_sizes", [20]):
            s = futures_window_store(p.get("raw_dir", "data/01_raw/futures"), w, freq,
                                     p.get("session_gap_minutes", 30), p.get("max_zero_return_frac", 0.5),
                                     p.get("aliases"))
            print(json.dumps(s["meta"].get("series", {}), indent=1))
            stores.append(s)
    return _run_all(stores, params)


def build_report(financials: pd.DataFrame, sectors: pd.DataFrame, futures: pd.DataFrame, params: dict) -> pd.DataFrame:
    cfg = _eval_cfg(params)
    return write_report(cfg.get("output_dir", "data/07_model_output/temporal_eval"),
                        params.get("report_dir", "data/08_reporting/temporal_eval"))


def build_report_standalone(params: dict) -> pd.DataFrame:
    return build_report(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), params)
