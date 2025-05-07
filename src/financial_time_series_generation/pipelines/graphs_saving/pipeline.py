from kedro.pipeline import Pipeline, node, pipeline
from .nodes import save_all_graphs_in_one_file, save_graphs_by_segment

def create_pipeline(**kwargs) -> Pipeline:
    # =============== saving graphs to file ======================================
    save_graphs_20 = node(
        func=save_all_graphs_in_one_file, 
        inputs=["visibility_graphs_dict_20", "params:output_file_20"], 
        outputs=None, 
        name="save_graphs_to_file_20"
    )

    save_ordinal_partition_graphs_20 = node(
        func=save_all_graphs_in_one_file, 
        inputs=["ordinal_partition_graphs_dict_20", "params:output_file_ordinal_partition_20"], 
        outputs=None, 
        name="save_ordinal_partition_graphs_to_file_20"
    )

    save_graphs_segments_20 = node(
                func=save_graphs_by_segment,
                inputs=["visibility_graphs_dict_20", "sliced_data_20", "params:segment_definitions", "params:output_directory_20"],  # Pass necessary parameters
                outputs=None,
                name="save_graphs_by_segment_20_node"
    )
    
    save_graphs_60 = node(
        func=save_all_graphs_in_one_file, 
        inputs=["visibility_graphs_dict_60", "params:output_file_60"], 
        outputs=None, 
        name="save_graphs_to_file_60"
    )

    save_graphs_segments_60 = node(
                func=save_graphs_by_segment,
                inputs=["visibility_graphs_dict_60", "sliced_data_60", "params:segment_definitions", "params:output_directory_60"],  # Pass necessary parameters
                outputs=None,
                name="save_graphs_by_segment_60_node"
    )
    return Pipeline([save_graphs_20, 
                     save_graphs_segments_20, 
                     save_ordinal_partition_graphs_20,
                     save_graphs_60,
                     save_graphs_segments_60
    ])