"""Kedro pipeline: distribution-similarity metrics for every method.

For each ``(method, window_size)`` pair we compute the same five numbers
(MMD, marginal Wasserstein, sliced Wasserstein, discriminative score,
predictive score) on a common subset of tickers, then aggregate into one
CSV per window size.

The real / synthetic inputs are pulled from existing catalog entries so
no new artifacts have to be regenerated.
"""

from functools import partial

from kedro.pipeline import Pipeline, node, pipeline

from financial_time_series_generation.nodes.evaluation_metrics import (
    compute_all_metrics,
    metrics_table,
)


def _evaluate(real, synth, params, *, method_name: str, window_size: int):
    return compute_all_metrics(
        real_data=real,
        synth_data=synth,
        method_name=method_name,
        window_size=window_size,
        max_per_ticker=params.get("max_per_ticker"),
        n_projections=params.get("n_projections", 128),
        nn_epochs=params.get("nn_epochs", 30),
        nn_hidden_dim=params.get("nn_hidden_dim", 24),
        seed=params.get("seed", 0),
    )


def _aggregate(*rows):
    return metrics_table(rows)


def _metric_node(method_name: str, real_input: str, synth_input: str,
                 window_size: int, output: str) -> node:
    return node(
        func=partial(_evaluate, method_name=method_name, window_size=window_size),
        inputs=[real_input, synth_input, "params:evaluation_metrics"],
        outputs=output,
        name=f"eval_metrics_{method_name}_w{window_size}",
    )


def create_pipeline(**kwargs) -> Pipeline:
    nodes = []

    # ---- window 20 ---------------------------------------------------------
    w20_methods = [
        ("NVG",              "ts2g2_synthetic_data_20"),
        ("HVG",              "ts2g2_horizontal_synthetic_data_20"),
        ("NVMG",             "ts2g2_visibility_multigraphs_synthetic_data_20"),
        ("TimeGAN_DS",       "downsampled_timegan_synthetic_data"),
        ("TimeGAN_SimDS",    "downsampled_similarity_timegan_synthetic_data"),
        ("cGAN",             "cgan_synthetic_data_20_final"),
        ("STS",              "sts_synthetic_data_20"),
        ("DiffusionTS_DS",   "diffusionTS_synthetic_data_downsampled_20_160"),
        ("DiffusionTS_SimDS","diffusionTS_synthetic_data_downsampled_similarity_20_160"),
        ("VRP",              "random_generated_dict_20"),
    ]
    for name, synth in w20_methods:
        out = f"eval_metrics_{name}_w20"
        nodes.append(_metric_node(name, "sliced_data_dict_20", synth, 20, out))

    nodes.append(
        node(
            func=_aggregate,
            inputs=[f"eval_metrics_{name}_w20" for name, _ in w20_methods],
            outputs="evaluation_metrics_w20",
            name="eval_metrics_aggregate_w20",
        )
    )

    # ---- window 60 ---------------------------------------------------------
    w60_methods = [
        ("NVG", "ts2g2_synthetic_data_60"),
        ("HVG", "ts2g2_horizontal_synthetic_data_60"),
        ("VRP", "random_generated_dict_60"),
    ]
    for name, synth in w60_methods:
        out = f"eval_metrics_{name}_w60"
        nodes.append(_metric_node(name, "sliced_data_dict_60", synth, 60, out))

    nodes.append(
        node(
            func=_aggregate,
            inputs=[f"eval_metrics_{name}_w60" for name, _ in w60_methods],
            outputs="evaluation_metrics_w60",
            name="eval_metrics_aggregate_w60",
        )
    )

    return pipeline(nodes)
