"""Temporal-structure evaluation pipeline (3rd revision round).

  kedro run --pipeline temporal_eval                 # everything
  kedro run --pipeline temporal_eval --tags futures  # one dataset family
  kedro run --pipeline temporal_eval_report          # rebuild tables from checkpoints

All evaluation nodes are resumable: re-running skips finished
(dataset, window, method, seed, task, protocol, classifier) results.
"""

from kedro.pipeline import Pipeline, node, pipeline

from .nodes import build_report, build_report_standalone, evaluate_financials, evaluate_futures, evaluate_sectors


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(evaluate_financials, ["sliced_data_20", "sliced_data_60", "params:temporal_eval"],
             "temporal_eval_financials_results", name="temporal_eval_financials", tags=["financials"]),
        node(evaluate_sectors, ["params:temporal_eval"],
             "temporal_eval_sectors_results", name="temporal_eval_sectors", tags=["sectors"]),
        node(evaluate_futures, ["params:temporal_eval"],
             "temporal_eval_futures_results", name="temporal_eval_futures", tags=["futures"]),
        node(build_report, ["temporal_eval_financials_results", "temporal_eval_sectors_results",
                            "temporal_eval_futures_results", "params:temporal_eval"],
             "temporal_eval_summary", name="temporal_eval_report", tags=["report"]),
    ])


def create_report_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(build_report_standalone, ["params:temporal_eval"], "temporal_eval_summary_standalone",
             name="temporal_eval_report_standalone"),
    ])
