"""In-process DiffusionTS pipeline (native PyTorch, see DiffusionTS_torch.py).

No external reference repo is wired up here -- there was no record anywhere
in this project of where/how the original run was done (no node file, config,
or path committed). This reimplements the method directly from the exact
hyperparameters already disclosed in main.tex's "Diffusion TS" subsection
(cosine beta schedule, 500 diffusion steps, L1 loss, hidden_dim=64, 2500
epochs, EMA, ReduceLROnPlateau, data in [-1,1], batch_size=64, window=20).

Produces the exact dataset names make_features/pipeline.py already expects:
  diffusionTS_synthetic_data_20_160
  diffusionTS_synthetic_data_downsampled_20_160
  diffusionTS_synthetic_data_downsampled_similarity_20_160
matching the paper's disclosed scope (window=20, 160 tickers only).

An additional window=60 node is included purely for the reviewer's runtime-
scaling request -- reduced epochs by default (diffusionts_epochs_60), NOT fed
into make_features/classification (no catalog consumer wired to it), since
the paper never disclosed a window=60 DiffusionTS configuration.

Run with:  kedro run --pipeline diffusionts
For a fast smoke test:  kedro run --pipeline diffusionts --params diffusionts_epochs=5,diffusionts_epochs_60=5
"""

from kedro.pipeline import Pipeline, node, pipeline

from financial_time_series_generation.nodes.DiffusionTS_torch import generate_synthetic_diffusionts_paral
from financial_time_series_generation.nodes.TimeGAN_convert import (
    downsample_sequences,
    downsample_by_similarity,
)


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            # --- Primary: matches the paper's disclosed setup exactly ---
            node(
                func=generate_synthetic_diffusionts_paral,
                inputs=[
                    "sliced_data_20", "params:window_size_20",
                    "params:diffusionts_epochs", "params:filter_tickers_160", "params:num_jobs",
                ],
                outputs="diffusionTS_synthetic_data_20_160",
                name="generate_synthetic_diffusionts_20_160",
            ),
            node(
                func=downsample_sequences,
                inputs=["diffusionTS_synthetic_data_20_160", "params:downsample_int"],
                outputs="diffusionTS_synthetic_data_downsampled_20_160",
                name="downsample_diffusionts_data_node",
            ),
            node(
                func=downsample_by_similarity,
                inputs=[
                    "params:window_size_20", "diffusionTS_synthetic_data_20_160", "params:downsample_int",
                ],
                outputs="diffusionTS_synthetic_data_downsampled_similarity_20_160",
                name="downsample_similarity_diffusionts_data_node",
            ),

            # --- Additional: window=60, timing-only (reduced epochs, not consumed downstream) ---
            node(
                func=generate_synthetic_diffusionts_paral,
                inputs=[
                    "sliced_data_60", "params:window_size_60",
                    "params:diffusionts_epochs_60", "params:filter_tickers_160", "params:num_jobs",
                ],
                outputs="diffusionTS_synthetic_data_60_160",
                name="generate_synthetic_diffusionts_60_160",
            ),
        ]
    )
