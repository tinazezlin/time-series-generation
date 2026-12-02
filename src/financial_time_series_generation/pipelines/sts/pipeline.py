"""Standalone STS generation pipeline (native PyTorch, GPU-batched, see
STS_torch.py).

Switched from the original TFP/TensorFlow implementation after validating
STS_torch against real TFP output on 5 tickers (mean/std/lag-1-autocorrelation
all in the same ballpark, ~3.7s/ticker on GPU vs. the CPU run's much slower
pace). Each ticker's windows are fit as ONE batched Kalman-filter/variational-
inference pass on GPU, replacing the CPU joblib-per-window parallelism that
was pegging every core.

Runs BOTH window sizes (20 and 60). window=20 keeps the original
`sts_synthetic_data_20` / `sts_synthetic_data_20_160` dataset names (consumed
by make_features / transformer_classification); window=60 adds new,
independent `sts_synthetic_data_60` / `sts_synthetic_data_60_160`.

  kedro run --pipeline sts
"""

from kedro.pipeline import Pipeline, node, pipeline

from financial_time_series_generation.nodes.STS import filter_synthetic_data
from financial_time_series_generation.nodes.STS_torch import run_sts_torch as run_sts


def _build_sts_pipeline(window_size_param: str, suffix: str):
    return [
        node(
            func=run_sts,
            inputs=dict(
                window_size=window_size_param,
                filter_tickers="params:filter_tickers_250",
            ),
            outputs=f"sts_synthetic_data_{suffix}",
            name=f"generate_synthetic_sts_paral_node_{suffix}",
        ),
        node(
            func=filter_synthetic_data,
            inputs=[f"sts_synthetic_data_{suffix}", "params:filter_tickers_160"],
            outputs=f"sts_synthetic_data_{suffix}_160",
            name=f"filter_synthetic_sts_paral_node_160_{suffix}",
        ),
    ]


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        _build_sts_pipeline("params:window_size_20", "20")
        + _build_sts_pipeline("params:window_size_60", "60")
    )
