"""Standalone cGAN generation pipeline (native PyTorch, see cGAN_torch.py).

  kedro run --pipeline cgan

Runs BOTH window sizes (20 and 60). window=20 keeps the original
`cgan_synthetic_data_20_final` dataset name (consumed by make_features /
transformer_classification); window=60 adds a new, independent
`cgan_synthetic_data_60_final`.

IMPORTANT CHANGE vs. the old two-node design: this used to be
run_cgan -> writes per-ticker files to `params:cgan_experiments` on disk ->
create_final_dict_from_experiments re-scans that folder to build the final
dict. That's dropped here, for two reasons found while adding window=60:
  1. `params:cgan_experiments` is a single fixed path
     ("data/05_synthetic_data/cgan_experiment_20") that doesn't even match
     where the generator actually writes its per-ticker cache
     (`cgan_experiment_{window_size}_160[_torch]`), so the re-scan step was
     already reading stale/wrong data before window=60 was introduced.
  2. create_final_dict_from_experiments has a side effect of overwriting
     data/05_synthetic_data/tickers.txt and tickers.json with whatever
     tickers it finds in that folder -- i.e. every cgan run would silently
     clobber the corrected 247-ticker selection (see
     replace_ticker_selections.py) with an unrelated list.
run_cgan_torch already returns the complete synthetic-data dict in-process
(no disk re-scan needed), so its output is wired directly to
cgan_synthetic_data_{suffix}_final below -- simpler, correct, and no longer
touches tickers.txt at all.
"""

from kedro.pipeline import Pipeline, node, pipeline

from financial_time_series_generation.nodes.cGAN_torch import run_cgan_torch as run_cgan


def _build_cgan_pipeline(window_size_param: str, suffix: str):
    return [
        node(
            func=run_cgan,
            inputs=dict(window_size=window_size_param, num_jobs="params:num_jobs"),
            outputs=f"cgan_synthetic_data_{suffix}_final",
            name=f"generate_synthetic_cgan_paral_node_{suffix}",
        ),
    ]


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        _build_cgan_pipeline("params:window_size_20", "20")
        + _build_cgan_pipeline("params:window_size_60", "60")
    )
