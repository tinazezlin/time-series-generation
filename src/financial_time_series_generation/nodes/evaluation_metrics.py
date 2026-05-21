"""Synthetic-data quality metrics for the Fiaingen revisions.

Implements the four metrics that Reviewer 2 explicitly asks for:

* Maximum Mean Discrepancy (MMD) with a mixture of RBF kernels.
* Wasserstein distance (per-time-step marginal mean, plus sliced Wasserstein
  over the joint distribution of windows).
* TimeGAN-style discriminative score (a small GRU is trained to tell real
  from synthetic; we report ``|accuracy - 0.5|`` on a held-out set, lower is
  better).
* TimeGAN-style predictive score (train one-step-ahead GRU on synthetic,
  evaluate MAE on real; lower is better).

All metrics accept windows in any of the shape conventions used in this
project: ``(N, T)``, ``(N, 1, T)`` or ``(N, T, 1)``. The helpers below
normalise to ``(N, T)``.

The functions are deliberately self-contained (no Kedro imports) so they
can also be invoked directly from a notebook.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


# ---------------------------------------------------------------------------
# Shape normalisation
# ---------------------------------------------------------------------------

def _flatten_window(arr, target_T: int | None = None) -> np.ndarray:
    """Reduce a per-ticker windows container to shape ``(N, T)``.

    The synthetic pickles stored in this project mix several conventions:
    clean 3-D ``(N, 1, T)`` or ``(N, T, 1)`` arrays for some methods,
    plain ``(N, T)`` for others, and — for a large fraction of real-data
    tickers — nested Python lists with the occasional empty / short
    window. This function copes with all of those and silently drops
    windows that don't match ``target_T`` (or the majority length if
    ``target_T`` is not supplied).
    """
    # Fast path: clean numeric ndarray.
    if isinstance(arr, np.ndarray) and arr.dtype != object:
        a = arr
        if a.ndim == 2:
            return a
        if a.ndim == 3:
            if a.shape[1] == 1:           # (N, 1, T)
                return a[:, 0, :]
            if a.shape[2] == 1:           # (N, T, 1)
                return a[:, :, 0]

    # Slow path: heterogeneous Python list / object-dtype ndarray.
    rows: list[np.ndarray] = []
    for entry in arr:
        try:
            r = np.asarray(entry, dtype=np.float64)
        except (ValueError, TypeError):
            continue
        r = np.squeeze(r)
        if r.ndim == 0 or r.size == 0:
            continue
        if r.ndim >= 2:
            r = r.flatten()
        rows.append(r.astype(np.float64))
    if not rows:
        return np.empty((0, 0), dtype=np.float64)

    if target_T is None:
        from collections import Counter
        target_T = Counter(len(r) for r in rows).most_common(1)[0][0]
    rows = [r for r in rows if r.shape[0] == target_T]
    if not rows:
        return np.empty((0, target_T), dtype=np.float64)
    return np.stack(rows, axis=0)


def stack_windows(
    data: Mapping[str, np.ndarray],
    tickers: Iterable[str] | None = None,
    max_per_ticker: int | None = None,
    seed: int = 0,
    target_T: int | None = None,
) -> np.ndarray:
    """Concatenate every ticker's windows into one ``(M, T)`` matrix.

    Args:
        data: ``{ticker: windows}`` mapping (real or synthetic).
        tickers: optional whitelist; if given, missing tickers are skipped.
        max_per_ticker: optional cap on windows kept per ticker (random
            sample with the supplied seed).
        seed: random seed used when sub-sampling.
        target_T: required window length; entries that don't match it
            after flattening are dropped silently (so we can tolerate a
            handful of malformed tickers without crashing the whole run).
    """
    rng = np.random.default_rng(seed)
    if tickers is None:
        tickers = list(data.keys())
    blocks = []
    for t in tickers:
        if t not in data:
            continue
        w = _flatten_window(data[t], target_T=target_T)
        if w.size == 0 or w.shape[1] == 0:
            continue
        if target_T is not None and w.shape[1] != target_T:
            continue
        valid = ~np.any(np.isnan(w), axis=1)
        w = w[valid]
        if w.size == 0:
            continue
        if max_per_ticker is not None and len(w) > max_per_ticker:
            idx = rng.choice(len(w), size=max_per_ticker, replace=False)
            w = w[idx]
        blocks.append(w.astype(np.float64))
    if not blocks:
        raise ValueError("No usable windows after filtering.")
    # Final guard: blocks must share their second dimension.
    Ts = {b.shape[1] for b in blocks}
    if len(Ts) > 1:
        raise ValueError(f"Mixed window lengths across tickers: {Ts}")
    return np.concatenate(blocks, axis=0)


def per_window_minmax(windows: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Scale each window to ``[0, 1]`` independently.

    Window-level min-max is the standard normalisation used in the TimeGAN
    benchmark; it removes per-asset price-level differences so the metric
    captures *shape*, not absolute scale.
    """
    w = windows.astype(np.float64, copy=True)
    lo = w.min(axis=1, keepdims=True)
    hi = w.max(axis=1, keepdims=True)
    return (w - lo) / (hi - lo + eps)


# ---------------------------------------------------------------------------
# Maximum Mean Discrepancy (MMD²) with a mixture of RBF kernels
# ---------------------------------------------------------------------------

def _median_pairwise_sq(x: np.ndarray, max_samples: int = 1000, seed: int = 0) -> float:
    """Median squared Euclidean distance — bandwidth heuristic."""
    rng = np.random.default_rng(seed)
    if len(x) > max_samples:
        x = x[rng.choice(len(x), size=max_samples, replace=False)]
    diffs = x[:, None, :] - x[None, :, :]
    sq = np.sum(diffs * diffs, axis=-1)
    iu = np.triu_indices_from(sq, k=1)
    med = float(np.median(sq[iu]))
    return med if med > 0 else 1.0


def mmd_rbf_squared(
    real: np.ndarray,
    synth: np.ndarray,
    sigma_scales: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
    max_samples: int = 2000,
    seed: int = 0,
) -> float:
    """Unbiased MMD² estimator with a sum of RBF kernels.

    Bandwidths are ``s * median(|x_i - x_j|²)`` for ``s`` in ``sigma_scales``;
    this is the standard "mixture-of-kernels" choice from MMD-GAN.
    """
    rng = np.random.default_rng(seed)
    real = real.astype(np.float64)
    synth = synth.astype(np.float64)
    if len(real) > max_samples:
        real = real[rng.choice(len(real), size=max_samples, replace=False)]
    if len(synth) > max_samples:
        synth = synth[rng.choice(len(synth), size=max_samples, replace=False)]

    med = _median_pairwise_sq(np.vstack([real, synth]), seed=seed)

    def _pair_sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (
            (a * a).sum(axis=1)[:, None]
            + (b * b).sum(axis=1)[None, :]
            - 2.0 * a @ b.T
        )

    d_xx = _pair_sqdist(real, real)
    d_yy = _pair_sqdist(synth, synth)
    d_xy = _pair_sqdist(real, synth)

    m = len(real)
    n = len(synth)
    mmd2 = 0.0
    for s in sigma_scales:
        gamma = 1.0 / (2.0 * s * med)
        k_xx = np.exp(-gamma * d_xx)
        k_yy = np.exp(-gamma * d_yy)
        k_xy = np.exp(-gamma * d_xy)
        np.fill_diagonal(k_xx, 0.0)
        np.fill_diagonal(k_yy, 0.0)
        term_xx = k_xx.sum() / (m * (m - 1))
        term_yy = k_yy.sum() / (n * (n - 1))
        term_xy = k_xy.sum() / (m * n)
        mmd2 += term_xx + term_yy - 2.0 * term_xy
    return float(mmd2)


# ---------------------------------------------------------------------------
# Wasserstein distances
# ---------------------------------------------------------------------------

def wasserstein_marginal(real: np.ndarray, synth: np.ndarray) -> float:
    """Mean 1-D Wasserstein over the per-time-step value distribution."""
    T = real.shape[1]
    return float(
        np.mean(
            [wasserstein_distance(real[:, t], synth[:, t]) for t in range(T)]
        )
    )


def wasserstein_sliced(
    real: np.ndarray,
    synth: np.ndarray,
    n_projections: int = 128,
    seed: int = 0,
) -> float:
    """Sliced Wasserstein-1 over random 1-D projections of the windows."""
    rng = np.random.default_rng(seed)
    T = real.shape[1]
    directions = rng.standard_normal((n_projections, T))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    projs_real = real @ directions.T
    projs_synth = synth @ directions.T
    return float(
        np.mean(
            [
                wasserstein_distance(projs_real[:, k], projs_synth[:, k])
                for k in range(n_projections)
            ]
        )
    )


# ---------------------------------------------------------------------------
# Discriminative + Predictive scores (TimeGAN protocol)
# ---------------------------------------------------------------------------

def _set_tf_determinism(seed: int) -> None:
    import os
    import random
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf  # noqa: F401  - imported lazily
    tf.keras.utils.set_random_seed(seed)


def discriminative_score(
    real: np.ndarray,
    synth: np.ndarray,
    hidden_dim: int = 24,
    epochs: int = 30,
    batch_size: int = 128,
    val_frac: float = 0.2,
    seed: int = 0,
) -> float:
    """Train a tiny GRU to tell real from synthetic; report ``|acc - 0.5|``.

    Following the TimeGAN evaluation protocol: lower is better (a value
    close to ``0`` means the classifier cannot separate the two
    distributions).
    """
    _set_tf_determinism(seed)
    import tensorflow as tf

    real3 = real[..., None]    # (N, T, 1)
    synth3 = synth[..., None]
    X = np.concatenate([real3, synth3], axis=0).astype(np.float32)
    y = np.concatenate(
        [np.ones(len(real3), dtype=np.float32), np.zeros(len(synth3), dtype=np.float32)]
    )
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]
    n_val = int(len(X) * val_frac)
    X_tr, X_va = X[n_val:], X[:n_val]
    y_tr, y_va = y[n_val:], y[:n_val]

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=X.shape[1:]),
            tf.keras.layers.GRU(hidden_dim),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        X_tr,
        y_tr,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        validation_data=(X_va, y_va),
    )
    _, acc = model.evaluate(X_va, y_va, verbose=0)
    return float(abs(acc - 0.5))


def predictive_score(
    real: np.ndarray,
    synth: np.ndarray,
    hidden_dim: int = 24,
    epochs: int = 30,
    batch_size: int = 128,
    seed: int = 0,
) -> float:
    """Train a one-step-ahead GRU on synthetic, evaluate MAE on real.

    Following the TimeGAN evaluation protocol: lower is better.
    """
    _set_tf_determinism(seed)
    import tensorflow as tf

    def _to_xy(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = w[:, :-1, None].astype(np.float32)     # (N, T-1, 1)
        y_ = w[:, 1:, None].astype(np.float32)     # next-step target
        return x, y_

    X_tr, Y_tr = _to_xy(synth)
    X_te, Y_te = _to_xy(real)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=X_tr.shape[1:]),
            tf.keras.layers.GRU(hidden_dim, return_sequences=True),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss="mae")
    model.fit(X_tr, Y_tr, epochs=epochs, batch_size=batch_size, verbose=0)
    mae = model.evaluate(X_te, Y_te, verbose=0)
    return float(mae)


# ---------------------------------------------------------------------------
# Orchestrator: one method, all metrics
# ---------------------------------------------------------------------------

def compute_all_metrics(
    real_data: Mapping[str, np.ndarray],
    synth_data: Mapping[str, np.ndarray],
    method_name: str,
    window_size: int,
    tickers: Iterable[str] | None = None,
    max_per_ticker: int | None = None,
    n_projections: int = 128,
    nn_epochs: int = 30,
    nn_hidden_dim: int = 24,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute MMD, Wasserstein and TimeGAN scores for one method.

    The shared ``tickers`` argument is what lets the comparison be apples
    to apples across methods that were generated on different ticker
    universes (e.g. DiffusionTS on 160 vs NVG on 1473): pass the smaller
    of the two so both sides expose the same assets.
    """
    if tickers is None:
        tickers = sorted(set(real_data.keys()) & set(synth_data.keys()))

    real = stack_windows(real_data, tickers=tickers,
                         max_per_ticker=max_per_ticker, seed=seed,
                         target_T=window_size)
    synth = stack_windows(synth_data, tickers=tickers,
                          max_per_ticker=max_per_ticker, seed=seed,
                          target_T=window_size)

    real_n = per_window_minmax(real)
    synth_n = per_window_minmax(synth)

    return {
        "method": method_name,
        "window_size": window_size,
        "n_tickers": len(set(tickers) & set(real_data.keys()) & set(synth_data.keys())),
        "n_real_windows": int(len(real_n)),
        "n_synth_windows": int(len(synth_n)),
        "mmd_rbf": mmd_rbf_squared(real_n, synth_n, seed=seed),
        "wasserstein_marginal": wasserstein_marginal(real_n, synth_n),
        "wasserstein_sliced": wasserstein_sliced(real_n, synth_n,
                                                  n_projections=n_projections,
                                                  seed=seed),
        "discriminative_score": discriminative_score(real_n, synth_n,
                                                     hidden_dim=nn_hidden_dim,
                                                     epochs=nn_epochs,
                                                     seed=seed),
        "predictive_score": predictive_score(real_n, synth_n,
                                              hidden_dim=nn_hidden_dim,
                                              epochs=nn_epochs,
                                              seed=seed),
    }


def metrics_table(rows: Iterable[Dict[str, float]]) -> pd.DataFrame:
    """Convenience: turn a list of ``compute_all_metrics`` outputs into a frame."""
    return pd.DataFrame(list(rows)).set_index("method")
