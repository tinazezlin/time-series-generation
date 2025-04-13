"""Project pipelines."""

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline
from financial_time_series_generation.pipelines.pipeline import create_pipeline  # Correct import



def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """
   # Register the default pipeline (or any other pipelines you define)
    return {
        "__default__": create_pipeline(),  # Register your pipeline here
    }