"""Standalone runner for the evaluation_metrics pipeline.

The full Kedro pipeline registry pulls in every project pipeline at
startup, which requires the full dep stack (yfinance, tsgm, ts2g2,
dtaidistance, catboost, ...). This driver computes the same metrics
without booting the registry, so the pipeline can run with only
numpy, pandas, scipy and tensorflow installed.

Usage:
    python scripts/run_evaluation_metrics.py
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path
from typing import Mapping

import pandas as pd
import yaml

# Make src/ importable without `pip install -e .`
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from financial_time_series_generation.nodes.evaluation_metrics import (
    compute_all_metrics,
    metrics_table,
)


def _load_pickle(path: Path) -> Mapping[str, object]:
    with path.open("rb") as f:
        return pickle.load(f)


def _load_params() -> dict:
    with (ROOT / "conf" / "base" / "parameters.yml").open() as f:
        params = yaml.safe_load(f) or {}
    return params.get("evaluation_metrics", {})


W20_METHODS = [
    ("NVG",              "data/05_synthetic_data/ts2g2_synthetic_data_20.pkl"),
    ("HVG",              "data/05_synthetic_data/ts2g2_horizontal_synthetic_data_20.pkl"),
    ("NVMG",             "data/05_synthetic_data/from_multigraphs/ts2g2_visibility_multigraphs_synthetic_data_20.pkl"),
    ("TimeGAN_DS",       "data/05_synthetic_data/timegan_synthetic_downsampled_20.pkl"),
    ("TimeGAN_SimDS",    "data/05_synthetic_data/timegan_synthetic_downsampled_similarity_20.pkl"),
    ("cGAN",             "data/05_synthetic_data/cgan_synthetic_paral_20_final.pkl"),
    ("STS",              "data/05_synthetic_data/sts_synthetic_paral_20.pkl"),
    ("DiffusionTS_DS",   "data/05_synthetic_data/diffusionTS_synthetic_downsampled_20_160.pkl"),
    ("DiffusionTS_SimDS","data/05_synthetic_data/diffusionTS_synthetic_downsampled_similarity_20_160.pkl"),
    ("VRP",              "data/05_synthetic_data/random_generated_20.pkl"),
]

W60_METHODS = [
    ("NVG", "data/05_synthetic_data/ts2g2_synthetic_data_60.pkl"),
    ("HVG", "data/05_synthetic_data/ts2g2_horizontal_synthetic_data_60.pkl"),
    ("VRP", "data/05_synthetic_data/random_generated_60.pkl"),
]


def _evaluate_set(real_path: Path, methods: list, window_size: int,
                  params: dict) -> pd.DataFrame:
    print(f"\n=== window {window_size} =====================================")
    print(f"loading real data: {real_path}")
    real = _load_pickle(real_path)
    print(f"  real: {len(real)} tickers")

    rows = []
    for name, synth_relpath in methods:
        synth_path = ROOT / synth_relpath
        if not synth_path.exists():
            print(f"[skip] {name}: file not found ({synth_relpath})")
            continue
        t0 = time.time()
        print(f"  [{name}] loading {synth_relpath} ...")
        synth = _load_pickle(synth_path)
        print(f"  [{name}] computing metrics on "
              f"{len(set(real.keys()) & set(synth.keys()))} shared tickers")
        try:
            row = compute_all_metrics(
                real_data=real,
                synth_data=synth,
                method_name=name,
                window_size=window_size,
                max_per_ticker=params.get("max_per_ticker"),
                n_projections=params.get("n_projections", 128),
                nn_epochs=params.get("nn_epochs", 30),
                nn_hidden_dim=params.get("nn_hidden_dim", 24),
                seed=params.get("seed", 0),
            )
            elapsed = time.time() - t0
            print(f"  [{name}] done in {elapsed:.1f}s -> "
                  f"MMD={row['mmd_rbf']:.4g}, "
                  f"W_marg={row['wasserstein_marginal']:.4g}, "
                  f"W_sliced={row['wasserstein_sliced']:.4g}, "
                  f"disc={row['discriminative_score']:.4g}, "
                  f"pred={row['predictive_score']:.4g}")
            rows.append(row)
        except Exception as e:
            print(f"  [{name}] FAILED: {type(e).__name__}: {e}")

    return metrics_table(rows)


def main() -> None:
    params = _load_params()
    print("parameters:", params)

    out_dir = ROOT / "data" / "07_model_output" / "evaluation_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    df20 = _evaluate_set(
        real_path=ROOT / "data" / "03_sliced_data" / "sliced_data_dict_20.pkl",
        methods=W20_METHODS,
        window_size=20,
        params=params,
    )
    out20 = out_dir / "evaluation_metrics_w20.csv"
    df20.to_csv(out20)
    print(f"\nwrote {out20}")

    df60 = _evaluate_set(
        real_path=ROOT / "data" / "03_sliced_data" / "sliced_data_dict_60.pkl",
        methods=W60_METHODS,
        window_size=60,
        params=params,
    )
    out60 = out_dir / "evaluation_metrics_w60.csv"
    df60.to_csv(out60)
    print(f"wrote {out60}")


if __name__ == "__main__":
    main()
