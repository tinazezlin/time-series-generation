"""
Replace the (currently non-functional, 1315-entry) tickers.txt / tickers_160.txt
with a real 250-and-160-style selection built from the 247 tickers that are
BOTH present in the current universe AND complete (no NaNs) -- per
ticker_overlap_analysis.py's output.

WHY: tickers.txt and tickers_160.txt are read by every pipeline module
(TimeGAN_torch/TimeGAN_tsgm, cGAN, STS, classification, graph_creation,
transformer_model) via the same filter_tickers==250 -> tickers.txt / else ->
tickers_160.txt convention. Right now both files hold the same 1315-entry
list (from the universe switch), so that convention no longer filters
anything -- it's a no-op. This script restores their intended role: a
~250-ish selection (all 247 complete tickers) and a 160 selection that is a
genuine SUBSET of it, consistent with how filter_synthetic_data downstream
expects to narrow an already-generated 250-set down to 160.

SAFE: backs up the current (1315-entry) files before overwriting, so nothing
is lost if some other step still needs the full list.

Usage (run on the server, after ticker_overlap_analysis.py has produced
tickers_still_complete.txt):
    python3 replace_ticker_selections.py --seed 0
"""
import argparse
import os
import shutil

import numpy as np


def load_list(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--complete-list", default="data/05_synthetic_data/tickers_still_complete.txt",
                     help="the 247-ticker pool written by ticker_overlap_analysis.py")
    ap.add_argument("--n-160", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tickers-path", default="data/05_synthetic_data/tickers.txt")
    ap.add_argument("--tickers-160-path", default="data/05_synthetic_data/tickers_160.txt")
    args = ap.parse_args()

    complete = load_list(args.complete_list)
    print(f"Loaded {len(complete)} complete tickers from {args.complete_list}")

    if len(complete) < args.n_160:
        raise SystemExit(
            f"Only {len(complete)} complete tickers available, cannot sample {args.n_160}. "
            f"Lower --n-160 or investigate why so few tickers are complete."
        )

    # Back up whatever is currently there (the stale 1315-entry lists) before overwriting.
    for path in (args.tickers_path, args.tickers_160_path):
        if os.path.exists(path):
            backup = path + ".bak_pre_247fix"
            if not os.path.exists(backup):  # don't clobber an existing backup on reruns
                shutil.copy(path, backup)
                print(f"Backed up {path} -> {backup}")

    # tickers.txt: ALL 247 complete tickers (the new "~250" selection).
    with open(args.tickers_path, "w") as f:
        f.write("\n".join(sorted(complete)) + "\n")
    print(f"Wrote {len(complete)} tickers -> {args.tickers_path}")

    # tickers_160.txt: a deterministic, seeded subset of the SAME 247 (so it's
    # a genuine subset, matching how filter_synthetic_data expects to narrow
    # an already-generated 250-set down to 160).
    rng = np.random.default_rng(args.seed)
    subset_160 = sorted(rng.choice(complete, size=args.n_160, replace=False).tolist())
    with open(args.tickers_160_path, "w") as f:
        f.write("\n".join(subset_160) + "\n")
    print(f"Wrote {len(subset_160)} tickers -> {args.tickers_160_path} (seed={args.seed})")

    print(f"""
Done. Every pipeline module that reads tickers.txt/tickers_160.txt (TimeGAN,
cGAN, STS, classification, graph_creation, transformer_model) will now use
this corrected {len(complete)}/{args.n_160} selection automatically -- no
further code changes needed.

Backups of the previous (1315-entry, non-functional) files are at:
  {args.tickers_path}.bak_pre_247fix
  {args.tickers_160_path}.bak_pre_247fix
""")


if __name__ == "__main__":
    main()
