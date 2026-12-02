"""
Re-run CatBoost classification with the paper-disclosed hyperparameters
(iterations=1000, early_stopping_rounds=100, random_seed=42 -- see the fix in
nodes/classification.py) WITHOUT touching the existing results that currently
back the paper's tables (data/07_model_output/*.pkl).

Design choices that make this safe / non-destructive:
  - Reuses the already-generated feature CSVs in data/04_feature/*.csv
    (skips the slow make_features Kedro step entirely -- that's the part that
    took ~1-2 min per dataset in your Kedro logs; this script only reruns the
    ~1 min CatBoost fit per dataset).
  - Writes every result to data/07_model_output_iter1000/ (a NEW directory),
    never to data/07_model_output/ (the directory the paper's numbers come
    from). Nothing in your current results is read for writing, only for
    side-by-side comparison at the end.
  - Prints a before/after table (old iterations=6000 numbers vs new
    iterations=1000 numbers) so you can decide whether the paper text should
    describe iterations=1000 (as currently written) or the table numbers
    should be regenerated to iterations=6000 instead.

This must be run in YOUR environment (the one with catboost/sklearn/scipy
installed, e.g. wherever the original Kedro `catboost_classification`
pipeline ran) -- catboost is not available in the sandbox that prepared this
script, so it could not be executed there.

Usage:
    python3 rerun_catboost_iter1000.py
"""
import os
import pickle
import pandas as pd

from financial_time_series_generation.nodes.classification import train_catboost

FEATURE_DIR = "data/04_feature"
OLD_RESULTS_DIR = "data/07_model_output"
NEW_RESULTS_DIR = "data/07_model_output_iter1000"
os.makedirs(NEW_RESULTS_DIR, exist_ok=True)

REAL_FILE = "orig_data_features_filtered.csv"

# name -> (synthetic feature csv, old results pkl to compare against)
METHODS = {
    "VRP (Ablation)": ("random_data_features_filtered.csv", "random_catboost_results.pkl"),
    "NVG": ("ts2g2_data_features_filtered.csv", "ts2g2_catboost_results.pkl"),
    "HVG": ("ts2g2_horizontal_data_features_filtered.csv", "ts2g2_horizontal_catboost_results.pkl"),
    "NVMG": ("ts2g2_multigraphs_data_features_filtered.csv", "ts2g2_multi_catboost_results.pkl"),
}


def load_old(name, fname):
    path = os.path.join(OLD_RESULTS_DIR, fname)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    real_df = pd.read_csv(os.path.join(FEATURE_DIR, REAL_FILE))

    print(f"{'Method':16s} {'split':10s} {'old(6000it)':>12s} {'new(1000it)':>12s}")
    print("-" * 56)

    summary = []
    for name, (synth_fname, old_fname) in METHODS.items():
        synth_path = os.path.join(FEATURE_DIR, synth_fname)
        if not os.path.exists(synth_path):
            print(f"[skip] {name}: {synth_path} not found")
            continue
        synth_df = pd.read_csv(synth_path)

        new_results_path = os.path.join(NEW_RESULTS_DIR, f"real_results_{name}.pkl")
        new_results = train_catboost(
            real_df, synth_df,
            results_path=new_results_path,
            real_results_saved=False,  # always refit real w/ the new hyperparameters too
        )

        # Persist the full dict (real/synthetic/mixed) for this method.
        out_path = os.path.join(NEW_RESULTS_DIR, f"{name.replace(' ', '_')}_catboost_results.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(new_results, f)

        old_results = load_old(name, old_fname)
        for split in ("real", "synthetic", "mixed"):
            old_test_auc = old_results[split][2] if old_results else None  # (train, val, test)
            new_test_auc = new_results[split][2]
            print(f"{name:16s} {split:10s} {str(old_test_auc):>12s} {new_test_auc:>12.5f}")
            summary.append({
                "method": name, "split": split,
                "old_test_auc_iter6000": old_test_auc,
                "new_test_auc_iter1000": new_test_auc,
            })

    pd.DataFrame(summary).to_csv(os.path.join(NEW_RESULTS_DIR, "comparison_summary.csv"), index=False)
    print(f"\nSaved comparison to {NEW_RESULTS_DIR}/comparison_summary.csv")
    print(f"New per-method results in {NEW_RESULTS_DIR}/ -- your existing {OLD_RESULTS_DIR}/ is untouched.")


if __name__ == "__main__":
    main()
