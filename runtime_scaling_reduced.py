"""
Reduced-scale runtime-vs-window-size check for the deep-learning baselines
(TimeGAN, cGAN, STS), to answer Reviewer 2's request for runtime scaling data
at window=60 (currently the paper only has empirical runtime at window=20 for
these methods -- window=60 numbers do not exist anywhere in the repo).

WHY REDUCED SCALE: the full 255-ticker runs already took 4+ days (TimeGAN) to
60 days (cGAN) at window=20 (Table "runtime_comparison" in the paper). We do
NOT need the full ticker set to answer "how does runtime scale with window
size" -- a small, fixed, identical ticker subset run at both window sizes is
sufficient and gets you a real, defensible number within a couple of hours
instead of days.

IMPORTANT CAVEATS:
  - This script was written and reviewed, but NOT executed, in the sandbox
    that prepared it: that sandbox has no tensorflow/torch/tsgm installed and
    no internet access to install them, and only 4 CPU cores / 3.8GB RAM
    (nowhere near enough anyway). Run this on your own server, where the
    Kedro `timegan`/`cgan`/`sts` pipelines already run successfully.
  - It calls your existing per-ticker generator functions directly (bypassing
    Kedro) so you don't pay Kedro's catalog/pipeline overhead for a
    throwaway timing run. If any function signature has drifted since this
    was read, you'll get an import/argument error immediately -- that's a
    5-minute fix, not a sign the approach is wrong.
  - DiffusionTS is NOT included: there is no in-repo node for it (per the
    paper, it's invoked via the external Diffusion-TS reference
    implementation). Time it separately by running that implementation on
    the same TICKER_SUBSET / SAMPLE_SIZE at window=20 and window=60 with a
    reduced epoch count (see suggestion at the bottom of this file).

Usage:
    python3 select_ticker_subset.py --n 100 --window-size 20   # run once, first
    python3 runtime_scaling_reduced.py
Output:
    data/08_analysis_output/runtime_scaling_reduced.csv
"""
import os
import time
import json
import pickle
import pandas as pd

# ---------------------------------------------------------------------------
# Config -- tune these based on how much time you actually have.
# ---------------------------------------------------------------------------
N_TICKERS = 100          # rescoped from 15 -> ~100 per the "close to 100 tickers" request
TICKER_LIST_FILE = "data/05_synthetic_data/tickers_100.txt"  # from select_ticker_subset.py;
                                                               # falls back to first-N-alphabetical if absent
TIMEGAN_EPOCHS = 1000    # keep identical to the main experiment for a valid comparison
CGAN_EPOCHS = 700        # keep identical to the main experiment for a valid comparison
STS_VARIATIONAL_STEPS = 150  # keep identical (STS is the cheap one; no need to cut it)
NUM_JOBS = int(os.environ.get("RUNTIME_SCALING_NUM_JOBS", "3"))  # override with e.g.
                                                                  # RUNTIME_SCALING_NUM_JOBS=12 python3 runtime_scaling_reduced.py

OUT_DIR = "data/08_analysis_output"
os.makedirs(OUT_DIR, exist_ok=True)


def load_sliced(window_size: int) -> pd.DataFrame:
    with open(f"sliced_data_{window_size}.pkl", "rb") as f:
        df = pickle.load(f)
    df = df.drop(columns=["Date", "Date_Sequence"], errors="ignore")

    # Prefer the fixed subset produced by select_ticker_subset.py (run that
    # first -- it applies the same completeness filter as the rest of the
    # pipeline and samples with a fixed seed so it's representative, not
    # just "first N alphabetically"). Falls back to alphabetical-first-N if
    # that file hasn't been generated yet, so this script still runs.
    if os.path.exists(TICKER_LIST_FILE):
        with open(TICKER_LIST_FILE) as f:
            wanted = [line.strip() for line in f if line.strip()]
        cols = [c for c in wanted if c in df.columns]
        if len(cols) < len(wanted):
            print(f"[warn] {len(wanted) - len(cols)} tickers from {TICKER_LIST_FILE} "
                  f"not found in sliced_data_{window_size}.pkl, using the {len(cols)} that matched")
    else:
        print(f"[warn] {TICKER_LIST_FILE} not found -- run select_ticker_subset.py first for a "
              f"representative sample. Falling back to first {N_TICKERS} tickers alphabetically.")
        cols = sorted(df.columns)[:N_TICKERS]

    return df[cols]


def time_it(label, fn, *args, **kwargs):
    print(f"\n[{label}] starting...")
    t0 = time.time()
    try:
        result = fn(*args, **kwargs)
        elapsed = time.time() - t0
        print(f"[{label}] done in {elapsed:.1f}s ({elapsed/60:.2f} min)")
        return elapsed, result, None
    except Exception as e:
        elapsed = time.time() - t0
        print(f"[{label}] FAILED after {elapsed:.1f}s: {e}")
        return elapsed, None, str(e)


def main():
    rows = []

    for window_size in (20, 60):
        print(f"\n{'='*70}\nWINDOW SIZE = {window_size}  (subset: {N_TICKERS} tickers)\n{'='*70}")
        sliced = load_sliced(window_size)
        print(f"Tickers used: {list(sliced.columns)}")

        # --- STS -------------------------------------------------------
        try:
            from financial_time_series_generation.nodes.STS import generate_synthetic_sts_cols
            elapsed, _, err = time_it(
                f"STS w={window_size}", generate_synthetic_sts_cols, sliced, window_size
            )
            rows.append({"method": "STS", "window_size": window_size,
                         "n_tickers": N_TICKERS, "seconds": elapsed, "error": err})
        except ImportError as e:
            print(f"[STS] skipped, import failed: {e}")

        # --- TimeGAN -----------------------------------------------------
        # TIMEGAN_BACKEND=torch selects the native-PyTorch, Keras-free path
        # (TimeGAN_torch.py) -- use this once validate_timegan_torch_gpu.py
        # confirms it trains cleanly on GPU. Defaults to the tsgm/Keras path
        # for backward compatibility.
        timegan_backend = os.environ.get("TIMEGAN_BACKEND", "tsgm")
        try:
            if timegan_backend == "torch":
                from financial_time_series_generation.nodes.TimeGAN_torch import (
                    generate_synthetic_timegan_paral_torch as generate_synthetic_timegan_paral,
                )
            else:
                from financial_time_series_generation.nodes.TimeGAN_tsgm import generate_synthetic_timegan_paral
            elapsed, _, err = time_it(
                f"TimeGAN[{timegan_backend}] w={window_size}", generate_synthetic_timegan_paral,
                sliced, window_size=window_size, epochs=TIMEGAN_EPOCHS,
                filter_tickers=None, num_jobs=NUM_JOBS,
            )
            rows.append({"method": f"TimeGAN[{timegan_backend}]", "window_size": window_size,
                         "n_tickers": N_TICKERS, "seconds": elapsed, "error": err})
        except ImportError as e:
            print(f"[TimeGAN] skipped, import failed: {e}")

        # --- cGAN --------------------------------------------------------
        try:
            from financial_time_series_generation.nodes.cGAN import generate_synthetic_cgan_cols
            elapsed, _, err = time_it(
                f"cGAN w={window_size}", generate_synthetic_cgan_cols,
                sliced, window_size, epochs=CGAN_EPOCHS, num_jobs=NUM_JOBS,
            )
            rows.append({"method": "cGAN", "window_size": window_size,
                         "n_tickers": N_TICKERS, "seconds": elapsed, "error": err})
        except ImportError as e:
            print(f"[cGAN] skipped, import failed: {e}")

        # Save incrementally so a crash on window=60 doesn't lose window=20 timing.
        df_out = pd.DataFrame(rows)
        df_out.to_csv(os.path.join(OUT_DIR, "runtime_scaling_reduced.csv"), index=False)
        print(f"\n[checkpoint] Saved {len(rows)} rows to {OUT_DIR}/runtime_scaling_reduced.csv")

    print("\n" + "=" * 70)
    print("SUMMARY (seconds, N_TICKERS subset)")
    print("=" * 70)
    print(pd.DataFrame(rows).pivot(index="method", columns="window_size", values="seconds"))
    print(f"\nFull results: {OUT_DIR}/runtime_scaling_reduced.csv")
    print("""
DiffusionTS (not automated here -- no in-repo node):
  Run your external Diffusion-TS reference implementation on the SAME
  100-ticker subset (data/05_synthetic_data/tickers_100.txt, generated by
  select_ticker_subset.py -- copy that exact ticker list) at window=20 and
  window=60, with a
  reduced epoch count for this timing-only run (suggest 300-500 instead of
  2500, and note in the paper that this specific run used fewer epochs and
  is reported for wall-clock scaling only, not folded into the quality
  comparison tables). Time it with a plain `time.time()` wrapper around the
  training call, same as this script does for the others.
""")


if __name__ == "__main__":
    main()
