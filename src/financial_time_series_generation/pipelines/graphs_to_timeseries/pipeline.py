from kedro.pipeline import Pipeline, node, pipeline
from .nodes import graphs_to_timeseries, multigraphs_to_timeseries, plot_original_vs_synthetic

def create_pipeline(**kwargs) -> Pipeline:
    # ============ ts2g2 method graphs to timeseries + tSNE plots =========================================================
    # NATURAL VISIBILITY
    graph_to_timeseries_20_node = node(
        func=graphs_to_timeseries,
        inputs=["visibility_graphs_dict_20","params:natural_visibility_strategy"],
        outputs="ts2g2_synthetic_data_20",
        name="graph_to_timeseries_20"
    )

    graph_to_timeseries_20_filtered_node = node(
        func=graphs_to_timeseries,
        inputs=["visibility_graphs_dict_20_filtered", "params:natural_visibility_strategy"],
        outputs="ts2g2_synthetic_data_20_fitered",
        name="graph_to_timeseries_20_filtered"
    )

    graph_to_timeseries_20_filtered_node_160 = node(
        func=graphs_to_timeseries,
        inputs=["visibility_graphs_dict_20_filtered_160", "params:natural_visibility_strategy"],
        outputs="ts2g2_synthetic_data_20_fitered_160",
        name="graph_to_timeseries_20_filtered_160"
    )

    graph_to_timeseries_60_node = node(
        func=graphs_to_timeseries,
        inputs=["visibility_graphs_dict_60", "params:natural_visibility_strategy"],
        outputs="ts2g2_synthetic_data_60",
        name="graph_to_timeseries_60"
    )
    # HORIZONTAL VISIBILITY
    horizontal_graph_to_timeseries_20_node = node(
        func=graphs_to_timeseries,
        inputs=["horizontal_visibility_graphs_dict_20","params:horizontal_visibility_strategy"],
        outputs="ts2g2_horizontal_synthetic_data_20",
        name="horizontal_graph_to_timeseries_20"
    )

    horizontal_graph_to_timeseries_20_filtered_node = node(
        func=graphs_to_timeseries,
        inputs=["horizontal_visibility_graphs_dict_20_filtered", "params:horizontal_visibility_strategy"],
        outputs="ts2g2_horizontal_synthetic_data_20_filtered",
        name="horizontal_graph_to_timeseries_20_filtered"
    )

    horizontal_graph_to_timeseries_20_filtered_node_160 = node(
        func=graphs_to_timeseries,
        inputs=["horizontal_visibility_graphs_dict_20_filtered_160", "params:horizontal_visibility_strategy"],
        outputs="ts2g2_horizontal_synthetic_data_20_filtered_160",
        name="horizontal_graph_to_timeseries_20_filtered_160"
    )

    horizontal_graph_to_timeseries_60_node = node(
        func=graphs_to_timeseries,
        inputs=["horizontal_visibility_graphs_dict_60", "params:horizontal_visibility_strategy"],
        outputs="ts2g2_horizontal_synthetic_data_60",
        name="horizontal_graph_to_timeseries_60"
    )

    # ORDINAL PARTITION
    ordinal_graph_to_timeseries_20_node = node(
        func=graphs_to_timeseries,
        inputs=["ordinal_partition_graphs_dict_20", "params:ordinal_parititon_strategy"],
        outputs="ts2g2_ordinal_synthetic_data_20",
        name="ordinal_graph_to_timeseries_20"
    )

    ordinal_graph_to_timeseries_60_node = node(
        func=graphs_to_timeseries,
        inputs=["ordinal_partition_graphs_dict_60",  "params:ordinal_parititon_strategy"],
        outputs="ts2g2_ordinal_synthetic_data_60",
        name="ordinal_graph_to_timeseries_60"
    )

    # QUANTILE
    quantile_graph_to_timeseries_20_node = node(
        func=graphs_to_timeseries,
        inputs=["quantile_graphs_dict_20", "params:quantile_strategy"],
        outputs="ts2g2_quantile_synthetic_data_20",
        name="quantile_graph_to_timeseries_20"
    )

    # =============== MULTIGRAPHS ================================================
    multigraph_to_timeseries_20_node = node(
        func=multigraphs_to_timeseries,
        inputs=["visibility_multigraphs_dict_20","ticker_map"],
        outputs="ts2g2_visibility_multigraphs_synthetic_data_20",
        name="multigraph_to_timeseries_20"
    )

    multigraph_to_timeseries_20_node_160 = node(
        func=multigraphs_to_timeseries,
        inputs=["visibility_multigraphs_dict_20_160","ticker_map_160"],
        outputs="ts2g2_visibility_multigraphs_synthetic_data_20_160",
        name="multigraph_to_timeseries_20_160"
    )

    # NOTE: no multigraph_to_timeseries_60_node here. NVMG-60 is produced
    # directly by graph_creation/pipeline.py's create_visibility_multigraphs_60
    # node (create_and_convert_multigraphs_streaming), which fuses graph
    # creation + sequence conversion per segment to stay memory-bounded (see
    # that pipeline for the full rationale - plain create_multigraphs +
    # multigraphs_to_timeseries segfaulted from unbounded memory accumulation
    # at window=60). Do not re-add a node here producing
    # ts2g2_visibility_multigraphs_synthetic_data_60 - visibility_multigraphs_dict_60
    # is intentionally never populated for window=60.

    # ========================= PLOT =========================================

    plot_original_synthetic_ts2g2_20 =  node(
        func=plot_original_vs_synthetic,
        inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:ticker", "params:segments", "params:filtering", "params:save_path"],
        outputs=None,
        name="plot_orig_synth_ts2g2_20_node"
    )
    return Pipeline([graph_to_timeseries_20_node, 
                     graph_to_timeseries_20_filtered_node,
                     graph_to_timeseries_20_filtered_node_160,
                     graph_to_timeseries_60_node, 
                     horizontal_graph_to_timeseries_20_node,
                     horizontal_graph_to_timeseries_20_filtered_node,
                      horizontal_graph_to_timeseries_20_filtered_node_160,
                     horizontal_graph_to_timeseries_60_node,
                     ordinal_graph_to_timeseries_20_node,
                     ordinal_graph_to_timeseries_60_node,
                     quantile_graph_to_timeseries_20_node,
                     multigraph_to_timeseries_20_node,
                     multigraph_to_timeseries_20_node_160,
                     plot_original_synthetic_ts2g2_20
    ])