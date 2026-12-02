"""
Check which tickers in the current universe are "complete" (no NaNs across
all windows) and how any ticker list you provide overlaps with that set.

Answers questions like: can we validly just re-run an existing ticker list
(the original 255, the 160, or any custom list) against the new data, or has
too much of it dropped out / gone incomplete, requiring a fresh subset?

Run this on the server (real data), not in a stale local checkout:

    # default: checks the original 255- and 160-ticker lists
    python3 ticker_overlap_analysis.py

    # check one or more of your own lists instead/as well (one ticker per line)
    python3 ticker_overlap_analysis.py --list data/05_synthetic_data/my_list.txt
    python3 ticker_overlap_analysis.py --list list_a.txt --list list_b.txt

For each list and each window size, writes the tickers that are BOTH in your
list AND complete to <original_name>_still_complete.txt next to the input,
so you can immediately use it as a filter_tickers-style list.
"""
import argparse
import os
import pickle
import numpy as np


def safe_eval(x):
    try:
        return eval(x, {"nan": np.nan})
    except Exception:
        return x


def load_list(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def is_complete(series):
    n_valid = 0
    for cell in series.dropna():
        v = safe_eval(cell) if isinstance(cell, str) else cell
        arr = np.asarray(v, dtype=float) if not isinstance(v, (int, float)) else np.array([v])
        if arr.size == 0 or np.isnan(arr).any():
            return False
        n_valid += 1
    return n_valid > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--list", dest="lists", action="append", default=None,
        help="path to a ticker list (one per line); repeatable. "
             "Defaults to the original 255- and 160-ticker lists if omitted.",
    )
    args = ap.parse_args()

    if args.lists:
        list_paths = args.lists
    else:
        list_paths = [
            "data/05_synthetic_data/tickers.txt",       # original 255
            "data/05_synthetic_data/tickers_160.txt",   # original 160
        ]

    named_lists = {}
    for path in list_paths:
        if not os.path.exists(path):
            print(f"[warn] {path} not found, skipping")
            continue
        named_lists[path] = set(load_list(path))

    for ws in (20, 60):
        pkl_path = f"sliced_data_{ws}.pkl"
        if not os.path.exists(pkl_path):
            print(f"[warn] {pkl_path} not found, skipping window_size={ws}")
            continue

        with open(pkl_path, "rb") as f:
            df = pickle.load(f)
        all_cols = set(c for c in df.columns if c not in ("Date", "Date_Sequence"))
        complete = set(c for c in all_cols if is_complete(df[c]))

        print(f"\n{'='*70}\nwindow_size={ws}\n{'='*70}")
        print(f"Total ticker columns in current universe: {len(all_cols)}")
        print(f"Complete (no-NaN) tickers in current universe: {len(complete)}")

        for path, tickers in named_lists.items():
            present = tickers & all_cols
            still_complete = tickers & complete
            new_only = complete - tickers
            print(f"\n-- {path} ({len(tickers)} tickers) --")
            print(f"  present as columns:      {len(present)}/{len(tickers)}")
            print(f"  present AND complete:    {len(still_complete)}/{len(tickers)}")
            print(f"  complete tickers NOT in this list: {len(new_only)}")

            if ws == 20:  # write once, using window=20 completeness as the reference filter
                stem, ext = os.path.splitext(path)
                out_path = f"{stem}_still_complete{ext or '.txt'}"
                with open(out_path, "w") as f:
                    f.write("\n".join(sorted(still_complete)) + "\n")
                print(f"  wrote {len(still_complete)} tickers -> {out_path}")

    print("""
INTERPRETATION:
  - If "present AND complete" is high (>90% of the list), you can validly
    re-run that exact list against the new data -- cleanest option, most
    comparable to any prior results generated from it.
  - If a large fraction dropped out (became incomplete or left the universe),
    note the before/after N in the paper/response letter, and consider a
    fresh representative subset instead (see select_ticker_subset.py).
""")


if __name__ == "__main__":
    main()
