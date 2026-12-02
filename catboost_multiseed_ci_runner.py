"""
Runs train_catboost_multiseed() (classification.py) for every method against
the current 160-ticker feature set -- the CatBoost-specific counterpart to
revision_rigor_analysis.py's logistic-regression sensitivity analysis, using
the actual classifier behind every headline table (CatBoost) instead of a
from-scratch linear model. This closes the "CatBoost-specific confidence
intervals... prepared but not yet executed" item flagged in
response_to_reviewers.md.

Requires the catboost + scikit-learn packages (available in the project venv;
NOT self-contained like revision_rigor_analysis.py, so this only runs on the
server, not offline).

HARDENING NOTE: revision_rigor_analysis.py's distributional-metrics phase
completed cleanly on the server (RSS logged flat throughout), but the
classifier-sensitivity phase -- a much lighter workload, no GPU/torch
involved at all -- still coincided with the server becoming unreachable.
Root cause is not confirmed (may be environmental/hardware rather than this
process's memory use), so rather than assume a fix, this script is hardened
for *cheap recovery*: it checkpoints after every method (writing the CSV/tex
incrementally) and skips methods already present in the checkpoint on a
rerun, so a crash mid-run costs at most one method's CatBoost fits, not the
whole run. Feature-file loading also goes through the same row-count guard
and (for consistency/future-proofing) chunked streaming read used in
revision_rigor_analysis.py, even though the current feature files are small
(~20k rows / ~10MB each, confirmed on the server) -- if a future file is
unexpectedly large this will refuse to load it instead of finding out the
hard way.

Run ON THE SERVER from the repo root, inside tmux/screen/nohup so an SSH
drop doesn't SIGHUP the process:
    tmux new -s catboost_ci
    python3 catboost_multiseed_ci_runner.py 2>&1 | tee catboost_multiseed_ci_output.log
    # Ctrl-b d to detach; tmux attach -t catboost_ci to check back in

Resume after an interruption (skips methods already checkpointed):
    python3 catboost_multiseed_ci_runner.py

Force-redo everything from scratch:
    python3 catboost_multiseed_ci_runner.py --force

Run just one method (useful to isolate which method, if any, is implicated):
    python3 catboost_multiseed_ci_runner.py --method "cGAN"

Outputs:
    data/08_analysis_output/catboost_multiseed_ci.csv   (checkpointed after every method)
    data/08_analysis_output/catboost_multiseed_ci.tex   (rewritten after every method)
    data/07_model_output_multiseed/<method>.pkl          (raw per-seed results, one per method)
"""
import gc
import os
import resource
import sys
import time

sys.path.insert(0, "src")

import pandas as pd

from financial_time_series_generation.nodes.classification import train_catboost_multiseed

FEATURE_DIR = "data/04_feature"
OUT_DIR = "data/08_analysis_output"
RESULTS_DIR = "data/07_model_output_multiseed"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CSV_PATH = os.path.join(OUT_DIR, "catboost_multiseed_ci.csv")
TEX_PATH = os.path.join(OUT_DIR, "catboost_multiseed_ci.tex")

MAX_SAFE_ROWS = 2_000_000   # same guard as revision_rigor_analysis.py
STREAM_CHUNKSIZE = 50_000

# Same 160-ticker method set as revision_rigor_analysis.py, for the same
# reason: it's the only feature set where all nine non-real methods share a
# matched real-data split (see the cGAN-scope caveat on
# tab:combined_auc_table for why the 255-ticker set can't be used uniformly).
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
N_SEEDS = 5


def _mem_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _log(msg):
    print(msg, flush=True)


def _safe_read_csv_streaming(path: str, chunksize: int = STREAM_CHUNKSIZE) -> pd.DataFrame:
    """Row-counts the file first (cheap, no parse) and refuses anything past
    MAX_SAFE_ROWS, then reads it via chunksize=... and concatenates -- so a
    surprisingly large file is never pulled fully into memory by a single
    pd.read_csv() call before any check can act. For the current ~20k-row
    feature files this is a formality (confirmed small on the server), but
    it costs nothing and removes the "assumed small" gap that bit us with
    revision_rigor_analysis.py."""
    with open(path, "rb") as f:
        n_rows = max(sum(1 for _ in f) - 1, 0)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    _log(f"    [read] {path}: {n_rows} rows, {size_mb:.1f} MB on disk")
    if n_rows > MAX_SAFE_ROWS:
        raise RuntimeError(
            f"{path} has {n_rows} rows (> MAX_SAFE_ROWS={MAX_SAFE_ROWS}); refusing to load."
        )
    chunks = []
    for chunk in pd.read_csv(path, chunksize=chunksize):
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True) if len(chunks) > 1 else chunks[0]
    del chunks
    return df


def _df_to_latex(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule",
              " & ".join(cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _save_checkpoint(rows):
    """Rewrites the CSV/tex from the accumulated rows so far. Called after
    every method (not just at the end) -- if the process dies mid-run, the
    methods already completed are not lost and a rerun skips them."""
    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    with open(TEX_PATH, "w") as f:
        f.write(_df_to_latex(df))
    return df


def _load_checkpoint():
    """Returns (rows_list, set_of_completed_method_names) from a prior
    partial run, or ([], set()) if no checkpoint exists yet."""
    if not os.path.exists(CSV_PATH):
        return [], set()
    df = pd.read_csv(CSV_PATH)
    rows = df.to_dict("records")
    done = set(df["Method"].tolist())
    return rows, done


def main():
    force = "--force" in sys.argv[1:]
    only_method = None
    if "--method" in sys.argv[1:]:
        idx = sys.argv.index("--method")
        only_method = sys.argv[idx + 1]

    if force and os.path.exists(CSV_PATH):
        _log(f"[--force] discarding existing checkpoint: {CSV_PATH}")
        rows, done = [], set()
    else:
        rows, done = _load_checkpoint()
        if done:
            _log(f"[resume] found checkpoint with {len(done)} method(s) already done: {sorted(done)}")

    _log(f"[main] streaming real file: {REAL_FILE}  (RSS={_mem_mb():.0f}MB)")
    real_df = _safe_read_csv_streaming(os.path.join(FEATURE_DIR, REAL_FILE))
    _log(f"[main] real loaded: {len(real_df)} rows  (RSS={_mem_mb():.0f}MB)")

    methods_to_run = METHODS.items() if only_method is None else [
        (n, f) for n, f in METHODS.items() if n == only_method
    ]
    if only_method is not None and not list(methods_to_run):
        _log(f"[error] --method {only_method!r} not found in METHODS: {list(METHODS)}")
        return

    for name, fname in methods_to_run:
        if name in done:
            _log(f"[skip] {name}: already in checkpoint (use --force to redo)")
            continue

        path = os.path.join(FEATURE_DIR, fname)
        if not os.path.exists(path):
            _log(f"[skip] {name}: {path} not found")
            continue

        t0 = time.time()
        _log(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        try:
            synth_df = _safe_read_csv_streaming(path)
            _log(f"[{name}] loaded {len(synth_df)} rows  (RSS={_mem_mb():.0f}MB)")
            results_path = os.path.join(
                RESULTS_DIR, f"{name.replace(' ', '_').replace('(', '').replace(')', '')}.pkl"
            )

            summary = train_catboost_multiseed(real_df, synth_df, results_path, n_seeds=N_SEEDS)

            row = {"Method": name, "N_seeds": N_SEEDS}
            for split in ("real", "synthetic", "mixed"):
                s = summary[split]
                lo, hi = s["test_auc_ci95"]
                row[f"{split}_AUC_mean"] = s["test_auc_mean"]
                row[f"{split}_AUC_std"] = s["test_auc_std"]
                row[f"{split}_AUC_CI95"] = f"[{lo:.5f}, {hi:.5f}]"
            rows.append(row)
            done.add(name)

            # Checkpoint immediately -- this is the main defense: if the next
            # method's CatBoost fits take down the host, this method's result
            # is already safely on disk and won't need to be recomputed.
            _save_checkpoint(rows)
            _log(f"[{name}] done in {time.time()-t0:.1f}s  (RSS={_mem_mb():.0f}MB)  "
                 f"real={row['real_AUC_mean']:.4f}  "
                 f"synthetic={row['synthetic_AUC_mean']:.4f}±{row['synthetic_AUC_std']:.4f}  "
                 f"mixed={row['mixed_AUC_mean']:.4f}±{row['mixed_AUC_std']:.4f}")
        except Exception as e:
            _log(f"[{name}] FAILED: {e!r} -- skipping, continuing with remaining methods "
                 f"(checkpoint so far is safe on disk)")
        finally:
            for var in ("synth_df",):
                locals().pop(var, None)
            gc.collect()

    df = _save_checkpoint(rows)
    _log(f"\n\nSaved: {CSV_PATH}\nSaved: {TEX_PATH}")
    _log("\n=== Summary ===")
    for _, row in df.iterrows():
        _log(f"{row['Method']:20s}  real={row['real_AUC_mean']:.4f}  "
             f"synthetic={row['synthetic_AUC_mean']:.4f}±{row['synthetic_AUC_std']:.4f}  "
             f"mixed={row['mixed_AUC_mean']:.4f}±{row['mixed_AUC_std']:.4f}")


if __name__ == "__main__":
    main()
