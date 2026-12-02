"""Project pipelines."""

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline, pipeline
from financial_time_series_generation.pipelines.pipeline import create_pipeline  # Correct import
from financial_time_series_generation.pipelines.data_preprocessing.pipeline import create_pipeline as dp_pipeline
from financial_time_series_generation.pipelines.data_preprocessing_only.pipeline import create_pipeline as dp_only_pipeline
from financial_time_series_generation.pipelines.catboost_classification.pipeline import create_pipeline as catboost_pipeline
from financial_time_series_generation.pipelines.features.pipeline import create_pipeline as features_pipeline
from financial_time_series_generation.pipelines.graph_creation.pipeline import create_pipeline as graphs_pipeline
from financial_time_series_generation.pipelines.graphs_to_timeseries.pipeline import create_pipeline as ts2g2_pipeline
from financial_time_series_generation.pipelines.tSNE.pipeline import create_pipeline as tsne_pipeline
from financial_time_series_generation.pipelines.graphs_saving.pipeline import create_pipeline as save_graphs_pipeline
from financial_time_series_generation.pipelines.transformer_classification.pipeline import create_pipeline as transformer_pipeline
from financial_time_series_generation.pipelines.reconstruction_analysis.pipeline import create_pipeline as reconstruction_analysis_pipeline
from financial_time_series_generation.pipelines.random_generator.pipeline import create_pipeline as random_generator_pipeline




from financial_time_series_generation.pipelines.dtw_analysis.pipeline import create_pipeline as dtw_pipeline
from financial_time_series_generation.pipelines.timegan.pipeline import create_pipeline as timegan_pipeline
from financial_time_series_generation.pipelines.cgan.pipeline import create_pipeline as cgan_pipeline
from financial_time_series_generation.pipelines.sts.pipeline import create_pipeline as sts_pipeline
from financial_time_series_generation.pipelines.temporal_evaluation.pipeline import (
    create_pipeline as temporal_eval_pipeline,
    create_report_pipeline as temporal_eval_report_pipeline,
)
from financial_time_series_generation.pipelines.diffusionts.pipeline import create_pipeline as diffusionts_pipeline


def _exclude_nodes(pipe: Pipeline, terms) -> Pipeline:
    """Return a copy of `pipe` with any node whose name contains one of `terms`
    (case-insensitive) removed. Used to build filtered variants that skip the
    TimeGAN / diffusionTS (and optionally cGAN / STS) branches."""
    terms = [t.lower() for t in terms]
    return Pipeline([n for n in pipe.nodes if not any(t in n.name.lower() for t in terms)])


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """
   # Register the default pipeline (or any other pipelines you define)
    return {
        "__default__": pipeline([
            create_pipeline(),
            dp_pipeline() 
        ]),  # Register your pipeline here
        "original": create_pipeline(),
        "data_preprocessing": dp_pipeline(),
        "data_preprocessing_only": dp_only_pipeline(),
        "create_graphs": graphs_pipeline(), 
        "save_graphs": save_graphs_pipeline(),
        "graphs_to_timeseries": ts2g2_pipeline(), 
        "tsne_plots": tsne_pipeline(), 
        "catboost_classification": catboost_pipeline(),
        "make_features": features_pipeline(),
        "dtw_analysis": dtw_pipeline(),
        "transformer_classification": transformer_pipeline(),
        "reconstruction_analysis": reconstruction_analysis_pipeline(),
        "random_generator": random_generator_pipeline(),
        "timegan": timegan_pipeline(),
        "cgan": cgan_pipeline(),
        "sts": sts_pipeline(),

        # --- 3rd revision round: temporal tasks, new datasets, simple baselines ---
        "temporal_eval": temporal_eval_pipeline(),
        "temporal_eval_report": temporal_eval_report_pipeline(),
        "diffusionts": diffusionts_pipeline(),

        # --- Filtered variants -------------------------------------------------
        # No TF backend needed: graph-based (ts2g2 / horizontal / multigraph) +
        # random branches only. Excludes timegan, diffusionTS, cgan and sts nodes.
        "make_features_graphs": _exclude_nodes(
            features_pipeline(), ["timegan", "diffusion", "cgan", "sts"]
        ),
        "catboost_graphs": _exclude_nodes(
            catboost_pipeline(), ["timegan", "diffusion", "cgan", "sts"]
        ),

        # "Everything except TimeGAN and diffusionTS" (still needs TF for the
        # cGAN / STS / transformer branches, and those generators must run first).
        "make_features_no_tg_dts": _exclude_nodes(
            features_pipeline(), ["timegan", "diffusion"]
        ),
        "catboost_no_tg_dts": _exclude_nodes(
            catboost_pipeline(), ["timegan", "diffusion"]
        ),
        "transformer_no_tg_dts": _exclude_nodes(
            transformer_pipeline(), ["timegan", "diffusion"]
        ),

        # "Everything except diffusionTS" -- for use once TimeGAN/cGAN/STS have
        # all been (re)generated via the torch rewrites but DiffusionTS hasn't
        # been run yet. Unblocks feature extraction + classification without
        # waiting on the separate external DiffusionTS reference implementation.
        "make_features_no_diffusion": _exclude_nodes(
            features_pipeline(), ["diffusion"]
        ),
        "catboost_no_diffusion": _exclude_nodes(
            catboost_pipeline(), ["diffusion"]
        ),
    }

