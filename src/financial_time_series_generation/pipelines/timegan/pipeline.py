"""In-process TimeGAN pipeline (native PyTorch, see TimeGAN_torch.py).

Replaces the legacy TimeGAN flow that shelled out to a separate TF1 virtualenv
(`kedro_tf1_env`) via subprocess. Trains a TimeGAN per ticker, produces
original-scale synthetic sequences, then applies the two downsampling/selection
strategies (DS = random, SimDS = DTW similarity) and the 160-ticker filter.

Runs BOTH window sizes (20 and 60) in one invocation. The window=20 dataset
names are kept exactly as before (they're consumed by make_features /
transformer_classification), and window=60 is added as new, separate
`_60`-suffixed datasets -- purely additive, nothing about the window=20 path
changed.

Run with:  kedro run --pipeline timegan
For a fast smoke test:  kedro run --pipeline timegan --params timegan_epochs=5
"""

from kedro.pipeline import Pipeline, node, pipeline

from financial_time_series_generation.nodes.TimeGAN_torch import (
    generate_synthetic_timegan_paral_torch as generate_synthetic_timegan_paral,
)
from financial_time_series_generation.nodes.TimeGAN_convert import (
    downsample_sequences,
    downsample_by_similarity,
)
from financial_time_series_generation.nodes.STS import filter_synthetic_data


def _build_timegan_pipeline(window_size_param: str, sliced_data_name: str, suffix: str):
    """suffix='20' reuses the original (pre-existing) dataset names so
    downstream consumers (make_features, transformer_classification) keep
    working unchanged. suffix='60' produces new, independent datasets."""
    original_scale = "timegan_synthetic_original_scale" if suffix == "20" else f"timegan_synthetic_original_scale_{suffix}"
    downsampled = "downsampled_timegan_synthetic_data" if suffix == "20" else f"downsampled_timegan_synthetic_data_{suffix}"
    downsampled_sim = (
        "downsampled_similarity_timegan_synthetic_data" if suffix == "20"
        else f"downsampled_similarity_timegan_synthetic_data_{suffix}"
    )
    filtered_160 = f"timegan_synthetic_data_{suffix}_160"

    return [
        node(
            func=generate_synthetic_timegan_paral,
            inputs=[
                sliced_data_name, window_size_param, "params:timegan_epochs",
                "params:filter_tickers_250", "params:num_jobs",
            ],
            outputs=original_scale,
            name=f"generate_synthetic_timegan_tsgm_{suffix}",
        ),
        node(
            func=downsample_sequences,
            inputs=[original_scale, "params:downsample_int"],
            outputs=downsampled,
            name=f"downsample_timegan_data_node_{suffix}",
        ),
        node(
            func=downsample_by_similarity,
            inputs=[window_size_param, original_scale, "params:downsample_int"],
            outputs=downsampled_sim,
            name=f"downsample_similarity_timegan_data_node_{suffix}",
        ),
        node(
            func=filter_synthetic_data,
            inputs=[downsampled, "params:filter_tickers_160"],
            outputs=filtered_160,
            name=f"filter_synthetic_timegan_160_{suffix}",
        ),
    ]


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        _build_timegan_pipeline("params:window_size_20", "sliced_data_20", "20")
        + _build_timegan_pipeline("params:window_size_60", "sliced_data_60", "60")
    )
