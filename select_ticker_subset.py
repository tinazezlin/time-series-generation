"""
Deterministic ~100-ticker subset selection from the (now 1315-ticker) universe,
for a fast-but-representative TimeGAN/cGAN/STS/DiffusionTS rerun.

Design:
  - Same completeness filter the paper already applies to the full dataset
    (Section 3, "Data Quality and Time Coverage"): drop tickers with any NaN
    in the window range, so the subset doesn't introduce a new confound.
  - Fixed-seed random sample (not just "first N alphabetically") so the
    subset is representative of the full universe rather than an artifact of
    ticker naming.
  - Written once, reused for BOTH window sizes and ALL of TimeGAN/cGAN/STS
    (and manually for DiffusionTS) -- so runtime and quality comparisons
    across methods are apples-to-apples on identical tickers.
  - Output format matches the existing tickers_160.txt / tickers_255.txt
    convention (one ticker per line), so it's a drop-in filter_tickers-style
    list, and is also directly usable by runtime_scaling_reduced.py.

Usage (run on the server, in the repo root, with the project venv active):
    python3 select_ticker_subset.py --n 100 --window-size 20 --seed 0
Output:
    data/05_synthetic_data/tickers_100.txt
"""
import argparse
import pickle
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="subset size")
    ap.add_argument("--window-size", type=int, default=20,
                     help="which sliced_data_{window_size}.pkl to filter completeness against")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="data/05_synthetic_data/tickers_100.txt")
    args = ap.parse_args()

    with open(f"sliced_data_{args.window_size}.pkl", "rb") as f:
        df = pickle.load(f)
    df = df.drop(columns=["Date", "Date_Sequence"], errors="ignore")

    print(f"Full universe: {len(df.columns)} tickers")

    # Same completeness rule as the rest of the pipeline: no NaNs anywhere
    # in this ticker's sliced-window column.
    def is_complete(col):
        series = df[col]
        # cells here are lists/arrays (sliced windows); flatten and check.
        for cell in series.dropna():
            arr = np.asarray(cell, dtype=float) if not isinstance(cell, (int, float)) else np.array([cell])
            if np.isnan(arr).any():
                return False
        return series.notna().sum() > 0

    complete_tickers = [c for c in df.columns if is_complete(c)]
    print(f"Complete (no-NaN) tickers: {len(complete_tickers)}")

    if len(complete_tickers) < args.n:
        print(f"WARNING: only {len(complete_tickers)} complete tickers available, "
              f"using all of them instead of {args.n}")
        subset = sorted(complete_tickers)
    else:
        rng = np.random.default_rng(args.seed)
        subset = sorted(rng.choice(complete_tickers, size=args.n, replace=False).tolist())

    with open(args.out, "w") as f:
        f.write("\n".join(subset) + "\n")

    print(f"Wrote {len(subset)} tickers to {args.out}")
    print("Reuse this exact file for TimeGAN / cGAN / STS / DiffusionTS, both window sizes,")
    print("so the runtime and quality comparison across methods stays apples-to-apples.")


if __name__ == "__main__":
    main()
