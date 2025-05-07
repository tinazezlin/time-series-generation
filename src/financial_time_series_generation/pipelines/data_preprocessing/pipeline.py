from kedro.pipeline import Pipeline, node, pipeline
from .nodes import fetch_stock_data, slice_data, dataframe_to_dict

def create_pipeline(**kwargs) -> Pipeline:
    # Create the node for fetching stock data
    fetch_stock_data_node = node(
        func=fetch_stock_data,
        inputs=["params:file_path", "params:sheet_name"],  # These would be parameters or data sets passed in
        outputs="stock_data",  # This is the output data set
        name="fetch_stock_data_node"
    )
     # Create the node for slicing stock data
    slice_data_node_20 = node(
        func=slice_data,
        inputs=dict(data="stock_data", window_size="params:window_size_20"),
        #outputs=["sliced_data_20", "sliced_data_60"],
        outputs="sliced_data_20",
        name="slice_stock_data_20"
    )

    sliced_to_dict_20 = node(
        func=dataframe_to_dict,
        inputs="sliced_data_20",
        outputs="sliced_data_dict_20",
        name="sliced_to_dict_20"
    )

    slice_data_node_60 = node(
        func=slice_data,
        inputs=dict(data="stock_data", window_size="params:window_size_60"),  # Stock data after fetching
        #outputs=["sliced_data_20", "sliced_data_60"],
        outputs="sliced_data_60",
        name="slice_stock_data_60"
    )

    sliced_to_dict_60 = node(
        func=dataframe_to_dict,
        inputs="sliced_data_60",
        outputs="sliced_data_dict_60",
        name="sliced_to_dict_60"
    )
    return Pipeline([fetch_stock_data_node, 
                     slice_data_node_20, 
                     sliced_to_dict_20,
                     slice_data_node_60, 
                     sliced_to_dict_60
    ])