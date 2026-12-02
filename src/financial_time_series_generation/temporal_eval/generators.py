"""Synthetic generators used by the temporal evaluation.

Every generator maps a dict {series_id: (n_windows, w) real windows} to a dict
of the same shape with one synthetic window per real window, and is seeded
deterministically.

Graph-based (ours) -- identical ts2g2 calls to the main pipeline
(``nodes/graph_creation.py`` + ``nodes/ts2g2.py``):
    nvg   natural visibility graph + random walk with restart, round-robin values
    hvg   horizontal visibility graph, same walk

Simple alternatives:
    vrp              values random permutation (original ablation)
    return_shuffle   permute the window's log returns and re-integrate from the
                     first price: same return multiset and endpoints, no order
    block_bootstrap  moving-block bootstrap of log returns (block length b)
                     drawn from the same series and split, started at the
                     window's first price: keeps dependence up to lag ~b

Optional deep baselines (need torch; cost hours, off by default):
    sts   batched PyTorch STS port (nodes/STS_torch.py)
    cgan  PyTorch cGAN port (nodes/cGAN_torch.py)
"""

from __future__ import annotations

import random
import time
from typing import Callable, Dict

import numpy as np

SIMPLE_METHODS = ("vrp", "return_shuffle", "block_bootstrap")
GRAPH_METHODS = ("nvg", "hvg")
DEEP_METHODS = ("sts", "cgan")


def _stable_salt(s: str) -> int:
    # hash() is randomized per process for str; use a stable checksum instead
    import zlib
    return zlib.crc32(s.encode("utf-8"))


# --------------------------------------------------------------------------- simple

def gen_vrp(windows: Dict[str, np.ndarray], seed: int, **_) -> Dict[str, np.ndarray]:
    out = {}
    for sid, w in windows.items():
        rng = np.random.default_rng([seed, _stable_salt(sid)])
        out[sid] = np.vstack([rng.permutation(row) for row in w]) if len(w) else w
    return out


def gen_return_shuffle(windows: Dict[str, np.ndarray], seed: int, **_) -> Dict[str, np.ndarray]:
    out = {}
    for sid, w in windows.items():
        rng = np.random.default_rng([seed, _stable_salt(sid), 1])
        if not len(w):
            out[sid] = w
            continue
        r = np.diff(np.log(w), axis=1)
        r = np.vstack([rng.permutation(row) for row in r])
        out[sid] = w[:, :1] * np.exp(np.concatenate([np.zeros((len(w), 1)), np.cumsum(r, axis=1)], axis=1))
    return out


def gen_block_bootstrap(windows: Dict[str, np.ndarray], seed: int, block_length: int = 5, **_) -> Dict[str, np.ndarray]:
    out = {}
    for sid, w in windows.items():
        rng = np.random.default_rng([seed, _stable_salt(sid), 2])
        if not len(w):
            out[sid] = w
            continue
        n = w.shape[1]
        r = np.diff(np.log(w), axis=1)  # (N, n-1): blocks never cross window boundaries
        b = max(1, min(block_length, n - 1))
        starts_per_row = n - 1 - b + 1
        synth = np.empty_like(r)
        for i in range(len(w)):
            seq = []
            while len(seq) < n - 1:
                row = rng.integers(len(r))
                st = rng.integers(starts_per_row)
                seq.extend(r[row, st:st + b])
            synth[i] = seq[: n - 1]
        out[sid] = w[:, :1] * np.exp(np.concatenate([np.zeros((len(w), 1)), np.cumsum(synth, axis=1)], axis=1))
    return out


# --------------------------------------------------------------------------- graph-based (ts2g2)

def _ts2g2_series(args):
    """Worker: generate one synthetic window per real window of one series."""
    sid, w, strategy, seed = args
    from ts2g2.core.model import Timeseries, TimeseriesPreprocessing, ToSequenceVisitor
    from ts2g2.from_graph.strategy_to_time_sequence import (
        StrategyNextValueInNodeRoundRobin, StrategySelectNextNodeRandomWithRestart)
    from ts2g2.to_graph.strategy_to_graph import (
        BuildTimeseriesToGraphHorizontalVisibilityStrategy, BuildTimeseriesToGraphNaturalVisibilityStrategy)

    build = (BuildTimeseriesToGraphNaturalVisibilityStrategy if strategy == "natural"
             else BuildTimeseriesToGraphHorizontalVisibilityStrategy)
    rows = []
    n = w.shape[1]
    for i, seq in enumerate(w):
        s = (seed * 1_000_003 + _stable_salt(sid) * 7919 + i) % (2 ** 32 - 1)
        random.seed(s)
        np.random.seed(s)
        g = Timeseries([float(v) for v in seq]).with_preprocessing(TimeseriesPreprocessing()).to_graph(
            build().get_strategy())
        res = g.to_sequence(
            ToSequenceVisitor()
            .next_node_strategy(StrategySelectNextNodeRandomWithRestart())
            .next_value_strategy(StrategyNextValueInNodeRoundRobin().skip_every_x_steps(1))
            .ts_length(len(g.graph))
        )
        arr = np.asarray(res.sequences, dtype=np.float64).reshape(-1)[:n]
        if len(arr) < n:  # defensive: pad with last value (never observed in practice)
            arr = np.concatenate([arr, np.repeat(arr[-1], n - len(arr))])
        rows.append(arr)
    return sid, np.vstack(rows)


def _gen_graph(strategy: str):
    def gen(windows: Dict[str, np.ndarray], seed: int, n_jobs: int = 1, **_) -> Dict[str, np.ndarray]:
        tasks = [(sid, w, strategy, seed) for sid, w in windows.items() if len(w)]
        if n_jobs == 1:
            results = [_ts2g2_series(t) for t in tasks]
        else:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_ts2g2_series)(t) for t in tasks)
        return dict(results)
    return gen


# --------------------------------------------------------------------------- optional deep baselines

def gen_sts(windows: Dict[str, np.ndarray], seed: int, num_variational_steps: int = 150, device: str = None, **_):
    import torch
    from financial_time_series_generation.nodes.STS_torch import fit_and_generate_sts_batch

    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for sid, w in windows.items():
        if not len(w):
            continue
        n = w.shape[1]
        sims = fit_and_generate_sts_batch(w.astype(np.float32), num_variational_steps=num_variational_steps,
                                          steps_forw=n, num_samples=1, device=device)
        out[sid] = np.vstack([np.asarray(s, dtype=np.float64).reshape(-1)[:n] for s in sims])
    return out


def gen_cgan(windows: Dict[str, np.ndarray], seed: int, epochs: int = 700, device: str = None, **_):
    import tempfile

    import pandas as pd
    import torch
    from financial_time_series_generation.nodes.cGAN_torch import _train_single_cgan_torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    with tempfile.TemporaryDirectory() as tmp:  # fresh dir: never reuse cached per-ticker outputs
        for sid, w in windows.items():
            if not len(w):
                continue
            n = w.shape[1]
            res = _train_single_cgan_torch(sid, pd.Series(list(w.tolist())), n, tmp, epochs, device)
            if res.get("data") is None:
                print(f"[cgan] {sid}: {res.get('status')} {res.get('error', '')}")
                continue
            out[sid] = np.asarray(res["data"], dtype=np.float64).reshape(len(res["data"]), -1)[:, :n]
    return out


GENERATORS: Dict[str, Callable] = {
    "vrp": gen_vrp,
    "return_shuffle": gen_return_shuffle,
    "block_bootstrap": gen_block_bootstrap,
    "nvg": _gen_graph("natural"),
    "hvg": _gen_graph("horizontal"),
    "sts": gen_sts,
    "cgan": gen_cgan,
}


def generate(method: str, windows: Dict[str, np.ndarray], seed: int, **kwargs):
    """Run a generator and return (synthetic_windows, seconds)."""
    if method not in GENERATORS:
        raise ValueError(f"unknown method {method}; choose from {sorted(GENERATORS)}")
    t0 = time.time()
    out = GENERATORS[method](windows, seed, **kwargs)
    return out, time.time() - t0
