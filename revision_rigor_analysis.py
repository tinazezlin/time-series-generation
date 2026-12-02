"""
Self-contained (numpy/pandas only -- no scipy/sklearn/catboost required) analysis
addressing Reviewer 2's rigor concerns, run against the current (post-revision)
160-ticker feature set -- the same one behind Table tab:combined_auc_table_160,
which is the only table with all nine non-real methods present on a matched
real-data split (see the cGAN-scope caveat added to tab:combined_auc_table for
why the 160-ticker set, not the 255-ticker one, is the right basis for an
apples-to-apples comparison across every method):

    Real               -> data/04_feature/orig_data_features_filtered_160.csv
    VRP baseline       -> data/04_feature/random_data_features_filtered_160.csv
    NVG (ours)         -> data/04_feature/ts2g2_data_features_filtered_160.csv
    HVG (ours)         -> data/04_feature/ts2g2_horizontal_data_features_filtered_160.csv
    NVMG (ours)        -> data/04_feature/ts2g2_multigraphs_data_features_filtered_160.csv
    TimeGAN-DS         -> data/04_feature/timegan_data_features_filtered_160.csv
    TimeGAN-SimDS      -> data/04_feature/timegan_similarity_data_features_filtered_160.csv
    cGAN               -> data/04_feature/cgan_data_features_filtered_160.csv
    STS                -> data/04_feature/sts_data_features_filtered_160.csv
    DiffusionTS-DS     -> data/04_feature/diffusionTS_data_downsampled_features_160.csv
    DiffusionTS-SimDS  -> data/04_feature/diffusionTS_data_downsampled_similarity_features_160.csv

It produces two things the paper currently only promises as "future work":

  1. Quantitative distributional metrics (Wasserstein-1D, MMD-RBF, KS statistic)
     between real and synthetic Value_1..Value_20 sequences, computed WITHOUT
     scipy/sklearn (pure numpy), so it runs anywhere, including offline sandboxes.

  2. A classifier-sensitivity + confidence-interval analysis using an
     L2-regularized logistic regression (also pure numpy) as a second classifier
     alongside CatBoost, with 5-seed repeated 80/10/10 splits and 95% CIs on
     ROC AUC (computed via the Mann-Whitney U statistic, no sklearn needed).

REVISION NOTE: previously this script's METHODS dict only covered the four
graph/VRP methods (the only ones with generated features at the time). All
nine non-real methods now have current, corrected feature files on disk
(post ticker-selection fix, post create_graphs empty-dict fix, post cGAN
architecture correction), so METHODS has been expanded to match Table
tab:combined_auc_table_160 in full, and REAL_FILE switched from the
255-ticker orig_data_features_filtered.csv to the 160-ticker
orig_data_features_filtered_160.csv so every method is compared against the
same real-data split.

Usage:
    python3 revision_rigor_analysis.py
Outputs:
    data/08_analysis_output/distributional_metrics.csv
    data/08_analysis_output/distributional_metrics.tex
    data/08_analysis_output/classifier_sensitivity_ci.csv
    data/08_analysis_output/classifier_sensitivity_ci.tex
"""
import gc
import os

# OOM-HARDENING NOTE: set BEFORE numpy is imported -- OpenBLAS/MKL/OMP read
# these env vars once at library-load time to decide their internal thread
# pool size, which defaults to the CPU's full thread count (16 on this
# machine). Every matrix op in this script is tiny (a few hundred KB), but a
# full-width thread pool still means 16x the thread-local scratch buffers and
# 16-way contention for whatever else may be running on the host at the same
# time. Capping this costs a small amount of speed (irrelevant here -- every
# method finishes in ~3s) in exchange for a much smaller footprint and less
# contention with anything else on the box.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import resource
import sys
import time

import numpy as np
import pandas as pd

np.random.seed(0)

FEATURE_DIR = "data/04_feature"
OUT_DIR = "data/08_analysis_output"
os.makedirs(OUT_DIR, exist_ok=True)

# OOM-HARDENING: cap this process's own virtual address space well below
# what the system could ever need for this workload (observed peak RSS so
# far: ~350MB), so a genuine runaway allocation -- from a bug we haven't
# found, or from any dependency -- raises a catchable Python MemoryError
# instead of ballooning far enough to threaten the whole host. 4GB is ~65x
# the largest RSS ever observed in this script, so this should never trip
# under normal operation, only as a hard backstop.
_MEMORY_LIMIT_BYTES = 4 * 1024 * 1024 * 1024


def _apply_memory_limit():
    try:
        resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_LIMIT_BYTES, _MEMORY_LIMIT_BYTES))
        print(f"[oom-guard] RLIMIT_AS capped at {_MEMORY_LIMIT_BYTES / (1024**3):.0f}GB", flush=True)
    except Exception as e:
        print(f"[oom-guard] could not set RLIMIT_AS: {e!r} (continuing without this guard)", flush=True)


_apply_memory_limit()


def _sys_mem_available_mb():
    """System-wide available memory (not just this process), read from
    /proc/meminfo's MemAvailable line -- the kernel's own estimate of how
    much can be allocated without swapping. This is what actually predicts
    an imminent OOM; our own process's RSS has stayed flat and tiny (<350MB)
    across every run so far, successful or not, so self-RSS alone was never
    going to explain a system-wide OOM if that's what this is."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except Exception:
        return None
    return None


def _check_sys_mem(tag, warn_below_mb=2048):
    avail = _sys_mem_available_mb()
    if avail is None:
        return
    level = "WARNING low" if avail < warn_below_mb else "ok"
    print(f"[sysmem:{level}] {tag}: system MemAvailable={avail:.0f}MB", flush=True)

# CRASH POST-MORTEM: the previous run of this script took down the server
# twice. wasserstein_1d() and ks_statistic() below operated on the FULL
# flattened Value_1..Value_20 arrays (only mmd_rbf subsampled), so if any of
# the newer 160-ticker feature files turns out much larger than the
# originally-inspected ones (never actually verified on the server for the
# newer TimeGAN/cGAN/STS/DiffusionTS files), those functions would allocate
# proportionally huge temporary arrays -- severe swap thrashing can hang a
# whole machine rather than just OOM-killing the one process. Every metric
# function is now capped via MAX_METRIC_SAMPLES. On top of that, file *loading*
# itself is now streamed (see _stream_sample_csv below) instead of reading the
# whole CSV into one DataFrame and subsampling afterward -- a pathologically
# large file never gets materialized in memory in the first place, only
# chunksize rows at a time plus a bounded running sample.
MAX_METRIC_SAMPLES = 20_000  # ample for a stable quantile/ECDF estimate
MAX_SAFE_ROWS = 2_000_000     # refuse to stream-sample anything drastically bigger than expected
STREAM_CHUNKSIZE = 50_000     # rows per pd.read_csv(chunksize=...) chunk while streaming


def _mem_mb():
    """Current process peak RSS in MB (self-monitoring, same pattern used
    elsewhere in this repo -- e.g. graph_creation.py's [MEMDEBUG] logging --
    for exactly this kind of unbounded-memory-growth diagnosis)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _log(msg):
    print(msg, flush=True)


def _subsample(arr: np.ndarray, max_n: int = MAX_METRIC_SAMPLES, seed: int = 0) -> np.ndarray:
    if len(arr) > max_n:
        rng = np.random.default_rng(seed)
        return arr[rng.choice(len(arr), max_n, replace=False)]
    return arr


def _count_csv_rows(path: str) -> int:
    """Cheap line count (byte-scan, no CSV parsing) used to size the stream
    sample and to refuse pathologically large files before any chunk of
    actual data is read."""
    with open(path, "rb") as f:
        n_lines = sum(1 for _ in f)
    return max(n_lines - 1, 0)  # minus header


def _stream_sample_csv(path: str, n_samples: int = MAX_METRIC_SAMPLES, seed: int = 0,
                        chunksize: int = STREAM_CHUNKSIZE):
    """Streams a CSV in bounded chunks (pd.read_csv(chunksize=...)) and keeps
    an approximately-uniform random sample of at most n_samples rows. The full
    file is never materialized as one in-memory DataFrame -- peak memory is
    bounded to roughly one chunk plus the running sample, regardless of how
    large the file on disk is. This replaces the earlier "load everything via
    pd.read_csv(), then subsample in numpy" approach, which still required a
    full read of the whole file before any bound could kick in. See the
    CRASH POST-MORTEM note above.

    Returns (sampled_df, n_rows_total) -- the total row count is preserved
    separately so report tables can still disclose the true dataset size even
    though the metrics themselves are computed on the bounded sample.
    """
    n_rows = _count_csv_rows(path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    _log(f"    [stream_sample] {path}: {n_rows} rows, {size_mb:.1f} MB on disk")
    if n_rows > MAX_SAFE_ROWS:
        raise RuntimeError(
            f"{path} has {n_rows} rows (> MAX_SAFE_ROWS={MAX_SAFE_ROWS}); "
            f"refusing to stream-sample. This is almost certainly an upstream "
            f"bug, not a legitimate 160-ticker feature file -- investigate "
            f"before raising the cap."
        )
    if n_rows == 0:
        return pd.read_csv(path), 0

    # Oversample slightly per-chunk so the final trim-down to exactly
    # n_samples is still close to a uniform draw, while still doing it all in
    # a single streaming pass (no second pass needed for a true reservoir).
    keep_frac = min(1.0, (n_samples / n_rows) * 1.5)
    rng = np.random.default_rng(seed)
    kept_chunks = []
    n_kept = 0
    for chunk in pd.read_csv(path, chunksize=chunksize):
        if keep_frac >= 1.0:
            kept_chunks.append(chunk)
            n_kept += len(chunk)
        else:
            mask = rng.random(len(chunk)) < keep_frac
            if mask.any():
                sampled = chunk.loc[mask]
                kept_chunks.append(sampled)
                n_kept += len(sampled)
        del chunk

    out = pd.concat(kept_chunks, ignore_index=True) if kept_chunks else pd.read_csv(path, nrows=0)
    del kept_chunks
    gc.collect()
    if len(out) > n_samples:
        out = out.sample(n=n_samples, random_state=seed).reset_index(drop=True)
    _log(f"    [stream_sample] {path}: kept {len(out)}/{n_rows} rows via {chunksize}-row streaming chunks "
         f"(RSS={_mem_mb():.0f}MB)")
    return out, n_rows

METHODS = {
    "VRP (Ablation)": "random_data_features_filtered_160.csv",
    "NVG (ours)": "ts2g2_data_features_filtered_160.csv",
    "HVG (ours)": "ts2g2_horizontal_data_features_filtered_160.csv",
    "NVMG (ours)": "ts2g2_multigraphs_data_features_filtered_160.csv",
    "TimeGAN-DS": "timegan_data_features_filtered_160.csv",
    "TimeGAN-SimDS": "timegan_similarity_data_features_filtered_160.csv",
    "cGAN": "cgan_data_features_filtered_160.csv",
    "STS": "sts_data_features_filtered_160.csv",
    "DiffusionTS-DS": "diffusionTS_data_downsampled_features_160.csv",
    "DiffusionTS-SimDS": "diffusionTS_data_downsampled_similarity_features_160.csv",
}
REAL_FILE = "orig_data_features_filtered_160.csv"
VALUE_COLS = [f"Value_{i}" for i in range(1, 20)]  # Value_1..Value_19 (Value_20 is the label driver)
ALL_VALUE_COLS = [f"Value_{i}" for i in range(1, 21)]


# ---------------------------------------------------------------------------
# Distributional metrics (pure numpy, no scipy)
# ---------------------------------------------------------------------------

def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    """1-Wasserstein distance between two 1D empirical distributions.
    Equivalent to scipy.stats.wasserstein_distance: mean absolute difference
    between the quantile functions, computed via a common-size interpolation
    of the sorted samples (no scipy dependency). Both inputs are capped to
    MAX_METRIC_SAMPLES before any O(n) array is built -- see the
    CRASH POST-MORTEM note above."""
    a = _subsample(a, seed=0)
    b = _subsample(b, seed=1)
    a = np.sort(a)
    b = np.sort(b)
    n = max(len(a), len(b))
    qa = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a)), a)
    qb = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(b)), b)
    return float(np.mean(np.abs(qa - qb)))


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (max distance between ECDFs).
    Capped the same way as wasserstein_1d, for the same reason."""
    a = _subsample(a, seed=2)
    b = _subsample(b, seed=3)
    data_all = np.concatenate([a, b])
    data_all.sort()
    cdf_a = np.searchsorted(np.sort(a), data_all, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), data_all, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def mmd_rbf(a: np.ndarray, b: np.ndarray, max_n: int = 1500, seed: int = 0) -> float:
    """Maximum Mean Discrepancy with an RBF kernel and the median-heuristic
    bandwidth, vectorized with numpy broadcasting (unbiased estimator).
    Subsamples to `max_n` points per group for tractability on large data."""
    rng = np.random.default_rng(seed)
    if len(a) > max_n:
        a = a[rng.choice(len(a), max_n, replace=False)]
    if len(b) > max_n:
        b = b[rng.choice(len(b), max_n, replace=False)]
    a = a.reshape(-1, 1)
    b = b.reshape(-1, 1)

    combined = np.vstack([a, b])
    # Median heuristic bandwidth from a subsample of pairwise distances.
    idx = rng.choice(len(combined), min(500, len(combined)), replace=False)
    sub = combined[idx]
    sq_dists = (sub - sub.T) ** 2
    sigma2 = np.median(sq_dists[sq_dists > 0])
    sigma2 = max(sigma2, 1e-6)
    gamma = 1.0 / (2 * sigma2)

    def rbf(x, y):
        sq = (x - y.T) ** 2
        return np.exp(-gamma * sq)

    Kxx = rbf(a, a)
    Kyy = rbf(b, b)
    Kxy = rbf(a, b)

    m, n = len(a), len(b)
    # Unbiased MMD^2 (exclude diagonal in Kxx/Kyy).
    sum_xx = (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1))
    sum_yy = (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
    sum_xy = Kxy.sum() / (m * n)
    mmd2 = sum_xx + sum_yy - 2 * sum_xy
    return float(max(mmd2, 0.0))


def _df_to_latex(df: pd.DataFrame) -> str:
    """Minimal LaTeX tabular writer (avoids pandas' jinja2-dependent to_latex)."""
    cols = list(df.columns)
    lines = [r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule",
              " & ".join(cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _normalize_windows(df: pd.DataFrame, base_floor: float = 1e-3, ratio_cap: float = 100.0) -> np.ndarray:
    """Per-window shape normalization: divide each window by its own first
    value. This isolates temporal *shape* fidelity from raw ticker price
    level (a $500 stock and a $50 stock are not different distributions in
    terms of the structure a generator needs to reproduce).

    Guards beyond exact-zero: a first value merely *close* to zero (rather
    than exactly zero) still survives the old base==0 check and produces a
    huge-but-finite ratio that can dominate a mean-based distance like
    Wasserstein-1D for the whole method, even though it reflects one
    degenerate window rather than a genuine shape mismatch. base_floor drops
    windows whose |first value| is below this absolute threshold (financial
    price levels are never legitimately this close to zero); ratio_cap then
    drops any surviving window whose normalized ratio still exceeds the cap,
    as a second line of defense against outlier-driven distortion."""
    vals = df[ALL_VALUE_COLS].values.astype(float)
    base = vals[:, [0]]
    base_small = np.abs(base) < base_floor
    n_dropped_base = int(base_small.sum())
    base[base_small] = np.nan
    norm = vals / base
    valid = ~np.isnan(norm).any(axis=1)
    over_cap = (np.abs(norm) > ratio_cap).any(axis=1)
    n_dropped_cap = int((valid & over_cap).sum())
    valid = valid & ~over_cap
    if n_dropped_base or n_dropped_cap:
        print(f"    [normalize] dropped {n_dropped_base} window(s) with |first value|<{base_floor}, "
              f"{n_dropped_cap} more with |ratio|>{ratio_cap}")
    return norm[valid].flatten()


def distributional_report():
    _log(f"[distributional_report] streaming real file: {REAL_FILE}  (RSS={_mem_mb():.0f}MB)")
    real, n_real = _stream_sample_csv(os.path.join(FEATURE_DIR, REAL_FILE), seed=1000)
    real_vals_raw = real[ALL_VALUE_COLS].values.flatten()
    real_vals_norm = _normalize_windows(real)
    _log(f"[distributional_report] real streamed: sample={len(real)} of {n_real} total rows  (RSS={_mem_mb():.0f}MB)")

    rows = []
    for name, fname in METHODS.items():
        t0 = time.time()
        path = os.path.join(FEATURE_DIR, fname)
        if not os.path.exists(path):
            _log(f"[skip] {name}: {path} not found")
            continue

        try:
            _log(f"\n[{name}] streaming {fname} ...")
            _check_sys_mem(name)
            synth, n_synth = _stream_sample_csv(path, seed=1001)
            synth_vals_raw = synth[ALL_VALUE_COLS].values.flatten()
            synth_vals_norm = _normalize_windows(synth)

            w1_raw = wasserstein_1d(real_vals_raw, synth_vals_raw)
            mmd2_raw = mmd_rbf(real_vals_raw, synth_vals_raw)
            ks_raw = ks_statistic(real_vals_raw, synth_vals_raw)

            w1_norm = wasserstein_1d(real_vals_norm, synth_vals_norm)
            mmd2_norm = mmd_rbf(real_vals_norm, synth_vals_norm)
            ks_norm = ks_statistic(real_vals_norm, synth_vals_norm)

            rows.append({
                "Method": name,
                "N_real_win": n_real,
                "N_synth_win": n_synth,
                "W1_raw": round(w1_raw, 3),
                "MMD2_raw": round(mmd2_raw, 6),
                "KS_raw": round(ks_raw, 4),
                "W1_shape_norm": round(w1_norm, 5),
                "MMD2_shape_norm": round(mmd2_norm, 6),
                "KS_shape_norm": round(ks_norm, 4),
            })
            _log(f"[{name}] raw: W1={w1_raw:9.3f} MMD2={mmd2_raw:9.6f} KS={ks_raw:.4f}  "
                 f"| shape-norm: W1={w1_norm:.5f} MMD2={mmd2_norm:.6f} KS={ks_norm:.4f}  "
                 f"({time.time()-t0:.1f}s, RSS={_mem_mb():.0f}MB)")
        except Exception as e:
            _log(f"[{name}] FAILED: {e!r} -- skipping, continuing with remaining methods")
        finally:
            # Explicit cleanup between iterations rather than relying on lazy
            # refcounting GC -- see CRASH POST-MORTEM note above.
            for var in ("synth", "synth_vals_raw", "synth_vals_norm"):
                locals().pop(var, None)
            gc.collect()

    df = pd.DataFrame(rows).sort_values("W1_shape_norm")
    csv_path = os.path.join(OUT_DIR, "distributional_metrics.csv")
    df.to_csv(csv_path, index=False)

    tex_path = os.path.join(OUT_DIR, "distributional_metrics.tex")
    with open(tex_path, "w") as f:
        f.write(_df_to_latex(df))
    _log(f"\nSaved: {csv_path}\nSaved: {tex_path}")
    return df


# ---------------------------------------------------------------------------
# Classifier sensitivity: pure-numpy L2-regularized logistic regression
# ---------------------------------------------------------------------------

def standardize(X_train, X_other_list):
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0] = 1.0
    out = [(X_train - mu) / sigma]
    for X in X_other_list:
        out.append((X - mu) / sigma)
    return out


def fit_logreg(X, y, l2=1.0, lr=0.1, n_iter=800, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = rng.normal(0, 0.01, size=d + 1)
    y = y.astype(float)
    for _ in range(n_iter):
        z = Xb @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        grad = Xb.T @ (p - y) / n
        grad[1:] += (l2 / n) * w[1:]  # don't regularize intercept
        w -= lr * grad
    return w


def predict_proba(X, w):
    Xb = np.hstack([np.ones((len(X), 1)), X])
    z = Xb @ w
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def roc_auc(y_true, y_score):
    """ROC AUC via the Mann-Whitney U statistic (rank-sum), no sklearn needed."""
    y_true = np.asarray(y_true)
    order = np.argsort(y_score)
    ranks = np.empty(len(y_score))
    ranks[order] = np.arange(1, len(y_score) + 1)
    # Average ranks for ties
    _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    avg_ranks = (sums / counts)[inv]

    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    sum_ranks_pos = avg_ranks[y_true == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def stratified_split(y, frac, seed):
    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    n0, n1 = int(len(idx0) * frac), int(len(idx1) * frac)
    sel = np.concatenate([idx0[:n0], idx1[:n1]])
    rest = np.concatenate([idx0[n0:], idx1[n1:]])
    rng.shuffle(sel)
    rng.shuffle(rest)
    return sel, rest


def run_one_seed(real_df, synth_df, seed):
    feat_cols = [c for c in real_df.columns if c not in ("Value_20", "Target")]

    Xr, yr = real_df[feat_cols].values.astype(float), real_df["Target"].values.astype(int)
    Xs, ys = synth_df[feat_cols].values.astype(float), synth_df["Target"].values.astype(int)

    train_idx, testval_idx = stratified_split(yr, 0.8, seed)
    val_rel, test_rel = stratified_split(yr[testval_idx], 0.5, seed + 100)
    val_idx, test_idx = testval_idx[val_rel], testval_idx[test_rel]

    X_train, y_train = Xr[train_idx], yr[train_idx]
    X_test, y_test = Xr[test_idx], yr[test_idx]

    # Synthetic train (resample to match real train size if needed)
    rng = np.random.default_rng(seed)
    n_needed = len(X_train)
    if len(Xs) >= n_needed:
        sel = rng.choice(len(Xs), n_needed, replace=False)
    else:
        sel = rng.choice(len(Xs), n_needed, replace=True)
    X_synth_train, y_synth_train = Xs[sel], ys[sel]

    # Mixed: half real half synthetic, same total size as X_train
    n_half = n_needed // 2
    real_half_idx = rng.choice(len(X_train), n_half, replace=False)
    synth_half_idx = rng.choice(len(X_synth_train), n_needed - n_half, replace=False)
    X_mixed = np.vstack([X_train[real_half_idx], X_synth_train[synth_half_idx]])
    y_mixed = np.concatenate([y_train[real_half_idx], y_synth_train[synth_half_idx]])

    results = {}
    for label, Xtr, ytr in [("real", X_train, y_train), ("synthetic", X_synth_train, y_synth_train), ("mixed", X_mixed, y_mixed)]:
        Xtr_std, Xte_std = standardize(Xtr, [X_test])
        w = fit_logreg(Xtr_std, ytr, l2=1.0, lr=0.3, n_iter=900, seed=seed)
        proba = predict_proba(Xte_std, w)
        results[label] = roc_auc(y_test, proba)
    return results


CLF_CSV_PATH = os.path.join(OUT_DIR, "classifier_sensitivity_ci.csv")
CLF_TEX_PATH = os.path.join(OUT_DIR, "classifier_sensitivity_ci.tex")


def _clf_save_checkpoint(rows):
    """Rewrites the CSV/tex from accumulated rows so far. Called after every
    method, not just at the end -- the previous version only wrote output
    once at the very end of the loop, so a crash mid-run (which has now
    happened during this exact phase on back-to-back attempts) lost all
    progress and left zero output files on disk, even for methods that had
    already finished. Mirrors the checkpoint pattern in
    catboost_multiseed_ci_runner.py."""
    df = pd.DataFrame(rows)
    df.to_csv(CLF_CSV_PATH, index=False)
    with open(CLF_TEX_PATH, "w") as f:
        f.write(_df_to_latex(df))
    return df


def _clf_load_checkpoint():
    if not os.path.exists(CLF_CSV_PATH):
        return [], set()
    df = pd.read_csv(CLF_CSV_PATH)
    return df.to_dict("records"), set(df["Method"].tolist())


def classifier_sensitivity_report(n_seeds=5, force=False, only_method=None):
    if force and os.path.exists(CLF_CSV_PATH):
        _log(f"[--force] discarding existing checkpoint: {CLF_CSV_PATH}")
        rows, done = [], set()
    else:
        rows, done = _clf_load_checkpoint()
        if done:
            _log(f"[resume] found checkpoint with {len(done)} method(s) already done: {sorted(done)}")

    _log(f"[classifier_sensitivity_report] streaming real file: {REAL_FILE}  (RSS={_mem_mb():.0f}MB)")
    real_df, n_real = _stream_sample_csv(os.path.join(FEATURE_DIR, REAL_FILE), seed=2000)
    _log(f"[classifier_sensitivity_report] real streamed: sample={len(real_df)} of {n_real} total rows  "
         f"(RSS={_mem_mb():.0f}MB)")

    methods_to_run = METHODS.items() if only_method is None else [
        (n, f) for n, f in METHODS.items() if n == only_method
    ]

    for name, fname in methods_to_run:
        if name in done:
            _log(f"[skip] {name}: already in checkpoint (use --force to redo)")
            continue

        path = os.path.join(FEATURE_DIR, fname)
        if not os.path.exists(path):
            _log(f"[skip] {name}: {path} not found")
            continue

        t0 = time.time()
        try:
            _check_sys_mem(name)
            synth_df, n_synth = _stream_sample_csv(path, seed=2001)
            _log(f"[{name}] streamed sample={len(synth_df)} of {n_synth} total rows  (RSS={_mem_mb():.0f}MB)")

            per_seed = {"real": [], "synthetic": [], "mixed": []}
            for s in range(n_seeds):
                ts0 = time.time()
                r = run_one_seed(real_df, synth_df, seed=s)
                for k in per_seed:
                    per_seed[k].append(r[k])
                _log(f"    [{name}] seed {s+1}/{n_seeds} done in {time.time()-ts0:.1f}s  (RSS={_mem_mb():.0f}MB)")

            row = {"Method": name, "Classifier": "LogisticRegression(numpy)", "N_seeds": n_seeds}
            for k, vals in per_seed.items():
                vals = np.array(vals)
                mean, std = vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0
                ci = 1.96 * std / np.sqrt(len(vals))
                row[f"{k}_AUC_mean"] = round(float(mean), 4)
                row[f"{k}_AUC_std"] = round(float(std), 4)
                row[f"{k}_AUC_CI95"] = f"[{mean - ci:.4f}, {mean + ci:.4f}]"
            rows.append(row)
            done.add(name)

            # Checkpoint immediately after each method -- see docstring note
            # on _clf_save_checkpoint above for why this matters here.
            _clf_save_checkpoint(rows)
            _log(f"[{name}] done in {time.time()-t0:.1f}s  real={row['real_AUC_mean']:.4f}  "
                 f"synth={row['synthetic_AUC_mean']:.4f}±{row['synthetic_AUC_std']:.4f}  "
                 f"mixed={row['mixed_AUC_mean']:.4f}  (RSS={_mem_mb():.0f}MB)")
        except Exception as e:
            _log(f"[{name}] FAILED: {e!r} -- skipping, continuing with remaining methods "
                 f"(checkpoint so far is safe on disk)")
        finally:
            locals().pop("synth_df", None)
            gc.collect()

    df = _clf_save_checkpoint(rows)
    _log(f"\nSaved: {CLF_CSV_PATH}\nSaved: {CLF_TEX_PATH}")
    return df


if __name__ == "__main__":
    # --dist-only / --classifier-only let a rerun skip the phase that already
    # completed and saved its output. --force discards classifier_sensitivity's
    # per-method checkpoint and redoes everything; --method restricts the
    # classifier phase to a single named method (useful to isolate which one,
    # if any, is implicated in a crash). Without --force, a rerun of the
    # classifier phase automatically resumes from its checkpoint.
    argv = sys.argv[1:]
    args = set(argv)
    run_dist = "--classifier-only" not in args
    run_clf = "--dist-only" not in args
    force = "--force" in args
    only_method = None
    if "--method" in argv:
        only_method = argv[argv.index("--method") + 1]

    if run_dist:
        print("=" * 70)
        print("1/2: Distributional metrics (Wasserstein / MMD / KS)")
        print("=" * 70)
        distributional_report()

    if run_clf:
        print("\n" + "=" * 70)
        print("2/2: Classifier sensitivity (Logistic Regression, 5-seed 95% CI)")
        print("=" * 70)
        classifier_sensitivity_report(n_seeds=5, force=force, only_method=only_method)
