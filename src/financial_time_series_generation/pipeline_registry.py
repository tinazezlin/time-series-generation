"""Project pipelines."""

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline, pipeline
from financial_time_series_generation.pipelines.pipeline import create_pipeline  # Correct import
from financial_time_series_generation.pipelines.data_preprocessing.pipeline import create_pipeline as dp_pipeline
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
from financial_time_series_generation.pipelines.evaluation_metrics.pipeline import create_pipeline as evaluation_metrics_pipeline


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
        "evaluation_metrics": evaluation_metrics_pipeline(),
    }

