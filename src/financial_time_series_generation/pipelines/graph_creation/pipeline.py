from kedro.pipeline import Pipeline, node, pipeline
from .nodes import create_graphs, create_multigraphs

def create_pipeline(**kwargs) -> Pipeline:
    visibility_graphs_20 = node(
        func=create_graphs, 
        inputs=["sliced_data_20", "params:natural_visibility_strategy"],
        outputs="visibility_graphs_dict_20", 
        name="create_visibility_graphs_20"
    )

    visibility_graphs_filtered_20 = node(
        func=create_graphs, 
        inputs=["sliced_data_20", "params:natural_visibility_strategy", "params:filter_tickers_250"],
        outputs="visibility_graphs_dict_20_filtered", 
        name="create_visibility_graphs_20_filtered"
    )

    visibility_graphs_filtered_20_160 = node(
        func=create_graphs, 
        inputs=["sliced_data_20", "params:natural_visibility_strategy", "params:filter_tickers_160"],
        outputs="visibility_graphs_dict_20_filtered_160", 
        name="create_visibility_graphs_20_filtered_160"
    )
    
    visibility_graphs_60 = node(
        func=create_graphs, 
        inputs=["sliced_data_60", "params:natural_visibility_strategy"],
        outputs="visibility_graphs_dict_60", 
        name="create_visibility_graphs_60"
    )

    horizontal_visibility_graphs_20 = node(
        func=create_graphs, 
        inputs=["sliced_data_20", "params:horizontal_visibility_strategy"],
        outputs="horizontal_visibility_graphs_dict_20", 
        name="create_horizontal_visibility_graphs_20"
    )

    horizontal_visibility_graphs_filtered_20 = node(
        func=create_graphs, 
        inputs=["sliced_data_20", "params:horizontal_visibility_strategy", "params:filter_tickers_250"],
        outputs="horizontal_visibility_graphs_dict_20_filtered", 
        name="create_horizontal_visibility_graphs_20_filtered"
    )

    horizontal_visibility_graphs_filtered_20_160 = node(
        func=create_graphs, 
        inputs=["sliced_data_20", "params:horizontal_visibility_strategy", "params:filter_tickers_160"],
        outputs="horizontal_visibility_graphs_dict_20_filtered_160", 
        name="create_horizontal_visibility_graphs_20_filtered_160"
    )
    
    horizontal_visibility_graphs_60 = node(
        func=create_graphs, 
        inputs=["sliced_data_60", "params:horizontal_visibility_strategy"],
        outputs="horizontal_visibility_graphs_dict_60", 
        name="create_horizontal_visibility_graphs_60"
    )

    ordinal_partition_graphs_20 = node(
        func=create_graphs, 
        inputs=["sliced_data_20", "params:ordinal_parititon_strategy"],
        outputs="ordinal_partition_graphs_dict_20", 
        name="create_ordinal_partition_graphs_20"
    )
    
    ordinal_partition_graphs_60 = node(
        func=create_graphs, 
        inputs=["sliced_data_60", "params:ordinal_parititon_strategy"],
        outputs="ordinal_partition_graphs_dict_60", 
        name="create_ordinal_partition_graphs_60"
    )

    quantile_graphs_20 = node(
        func=create_graphs, 
        inputs=["sliced_data_20", "params:quantile_strategy"],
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
                     visibility_multigraphs_20_160
    ])