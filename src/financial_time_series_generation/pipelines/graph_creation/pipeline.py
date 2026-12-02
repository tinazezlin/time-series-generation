from kedro.pipeline import Pipeline, node, pipeline
from .nodes import create_graphs, create_multigraphs, create_and_convert_multigraphs_streaming

def create_pipeline(**kwargs) -> Pipeline:
    # NOTE: inputs are given as a name->dataset dict (rather than a positional
    # list) for every create_graphs node below. create_graphs() now takes a
    # window_size kwarg purely to label its runtime-log entries/filenames
    # correctly (see nodes/graph_creation.py docstring for why -- the old code
    # hardcoded the literal key "window_size_20" regardless of which window
    # was actually run). Using named inputs avoids any risk of a window_size
    # value accidentally landing in the filter_tickers positional slot.
    visibility_graphs_20 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_20", "strategy": "params:natural_visibility_strategy", "window_size": "params:window_size_20"},
        outputs="visibility_graphs_dict_20",
        name="create_visibility_graphs_20"
    )

    visibility_graphs_filtered_20 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_20", "strategy": "params:natural_visibility_strategy", "filter_tickers": "params:filter_tickers_250", "window_size": "params:window_size_20"},
        outputs="visibility_graphs_dict_20_filtered",
        name="create_visibility_graphs_20_filtered"
    )

    visibility_graphs_filtered_20_160 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_20", "strategy": "params:natural_visibility_strategy", "filter_tickers": "params:filter_tickers_160", "window_size": "params:window_size_20"},
        outputs="visibility_graphs_dict_20_filtered_160",
        name="create_visibility_graphs_20_filtered_160"
    )

    visibility_graphs_60 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_60", "strategy": "params:natural_visibility_strategy", "window_size": "params:window_size_60"},
        outputs="visibility_graphs_dict_60",
        name="create_visibility_graphs_60"
    )

    horizontal_visibility_graphs_20 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_20", "strategy": "params:horizontal_visibility_strategy", "window_size": "params:window_size_20"},
        outputs="horizontal_visibility_graphs_dict_20",
        name="create_horizontal_visibility_graphs_20"
    )

    horizontal_visibility_graphs_filtered_20 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_20", "strategy": "params:horizontal_visibility_strategy", "filter_tickers": "params:filter_tickers_250", "window_size": "params:window_size_20"},
        outputs="horizontal_visibility_graphs_dict_20_filtered",
        name="create_horizontal_visibility_graphs_20_filtered"
    )

    horizontal_visibility_graphs_filtered_20_160 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_20", "strategy": "params:horizontal_visibility_strategy", "filter_tickers": "params:filter_tickers_160", "window_size": "params:window_size_20"},
        outputs="horizontal_visibility_graphs_dict_20_filtered_160",
        name="create_horizontal_visibility_graphs_20_filtered_160"
    )

    horizontal_visibility_graphs_60 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_60", "strategy": "params:horizontal_visibility_strategy", "window_size": "params:window_size_60"},
        outputs="horizontal_visibility_graphs_dict_60",
        name="create_horizontal_visibility_graphs_60"
    )

    ordinal_partition_graphs_20 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_20", "strategy": "params:ordinal_parititon_strategy", "window_size": "params:window_size_20"},
        outputs="ordinal_partition_graphs_dict_20",
        name="create_ordinal_partition_graphs_20"
    )

    ordinal_partition_graphs_60 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_60", "strategy": "params:ordinal_parititon_strategy", "window_size": "params:window_size_60"},
        outputs="ordinal_partition_graphs_dict_60",
        name="create_ordinal_partition_graphs_60"
    )

    quantile_graphs_20 = node(
        func=create_graphs,
        inputs={"sliced_data": "sliced_data_20", "strategy": "params:quantile_strategy", "window_size": "params:window_size_20"},
        outputs="quantile_graphs_dict_20",
        name="create_quantile_graphs_20"
    )

    # =============== MULTIGRAPHS ================================================
    visibility_multigraphs_20 = node(
        func=create_multigraphs, 
        inputs=["params:window_size_20","sliced_data_20", "params:natural_visibility_strategy"],
        outputs=["visibility_multigraphs_dict_20", "ticker_map"],
        name="create_visibility_multigraphs_20"
    )

    visibility_multigraphs_20_160 = node(
        func=create_multigraphs,
        inputs=["params:window_size_20","sliced_data_20", "params:natural_visibility_strategy"],
        outputs=["visibility_multigraphs_dict_20_160", "ticker_map_160"],
        name="create_visibility_multigraphs_20_160"
    )

    # NVMG at window=60 (added for paper completeness: extends the window-length
    # ablation, which previously covered NVG/HVG only, to all three proposed
    # graph-based methods). Note create_multigraphs_fun hardcodes the 160-ticker
    # selection internally (same as the window=20 multigraph nodes above), so this
    # is not a "whole universe" run like the NVG/HVG-60-whole nodes.
    #
    # Uses the fused/streaming variant (create_and_convert_multigraphs_streaming),
    # NOT create_multigraphs: at window=60 each segment's fully-linked multigraph
    # costs ~650MB (9000 nodes / ~1.3M edges - by_value linking's edge count grows
    # roughly quadratically with node count within a segment, and window=60's
    # 3x-longer sequences push segment size well past window=20's). The plain
    # create_multigraphs accumulates every segment's graph in memory before
    # returning, which segfaulted (RAM+swap exhaustion, confirmed via [MEMDEBUG]
    # instrumentation showing linear, unbounded growth across segments) around
    # segment ~35 of 100+. The streaming variant converts each segment to its
    # synthetic sequence immediately and discards the graph, bounding peak memory
    # to ~1 segment regardless of total segment count, and outputs the FINAL
    # synthetic time series directly - so this node produces
    # ts2g2_visibility_multigraphs_synthetic_data_60 straight from sliced_data_60,
    # skipping the intermediate visibility_multigraphs_dict_60 pickle stage that
    # graphs_to_timeseries/pipeline.py uses for the (memory-safe) window=20 case.
    visibility_multigraphs_60_streaming = node(
        func=create_and_convert_multigraphs_streaming,
        inputs=["params:window_size_60", "sliced_data_60", "params:natural_visibility_strategy"],
        outputs="ts2g2_visibility_multigraphs_synthetic_data_60",
        name="create_visibility_multigraphs_60"
    )
    return Pipeline([visibility_graphs_20,
                     visibility_graphs_filtered_20,
                     visibility_graphs_filtered_20_160,
                     visibility_graphs_60,
                     horizontal_visibility_graphs_20,
                     horizontal_visibility_graphs_filtered_20,
                     horizontal_visibility_graphs_filtered_20_160,
                     horizontal_visibility_graphs_60,
                     ordinal_partition_graphs_20,
                     ordinal_partition_graphs_60,
                     quantile_graphs_20,
                     visibility_multigraphs_20,
                     visibility_multigraphs_20_160,
                     visibility_multigraphs_60_streaming
    ])