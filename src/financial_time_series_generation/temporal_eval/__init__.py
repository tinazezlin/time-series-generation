"""Temporal-structure evaluation suite (third-round revision).

Extends the original evaluation (binary next-step direction on daily
Financials equities) with:

* temporal-structure-sensitive downstream tasks (momentum persistence,
  trend acceleration/deceleration, volatility clustering, volatility
  expansion/contraction) -- see ``tasks.py``;
* additional datasets: daily equities from non-financial sectors
  (``sector_data.py``) and intraday commodity futures (``futures_data.py``);
* additional simple baselines (return shuffle, block bootstrap) next to VRP
  -- see ``generators.py``;
* temporal / graph-structural fidelity metrics -- see ``fidelity.py``;
* a resumable, checkpointed TSTR/TRTR/mixed evaluation runner with a
  chronological (leakage-free) split -- see ``evaluate.py``.

All window data is passed around in one common format, a *window store*::

    {"name": str,
     "window_size": int,
     "windows": {series_id: np.ndarray of shape (n_windows, window_size)},
     "meta": {...}}

where the windows of every series are non-overlapping and in chronological
order.
"""
