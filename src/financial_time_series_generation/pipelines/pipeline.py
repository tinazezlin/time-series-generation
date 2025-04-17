from kedro.pipeline import Pipeline, node
from financial_time_series_generation.nodes.data_fetching import fetch_stock_data  
from financial_time_series_generation.nodes.slicing_data import slice_data, dataframe_to_dict  
from financial_time_series_generation.nodes.graph_creation import create_graphs, save_all_graphs_in_one_file, save_graphs_by_segment, create_multigraphs
#export PYTHONPATH=$PYTHONPATH:/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation/ts2g2
#export PYTHONPATH="/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation/TimeGAN:$PYTHONPATH"
#export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
#export PATH=$JAVA_HOME/bin:$PATH


from financial_time_series_generation.nodes.tSNE import generate_tsne_plot
from financial_time_series_generation.nodes.ts2g2 import graphs_to_timeseries, plot_original_vs_synthetic, multigraphs_to_timeseries
from financial_time_series_generation.nodes.dtw import compute_dtw_distances, plot_most_similar_dtw


#from financial_time_series_generation.nodes.graph_creation import create_visibility_graphs, save_all_graphs_in_one_file
from financial_time_series_generation.nodes.TimeGAN_tsgm import generate_synthetic_timegan 
from financial_time_series_generation.nodes.cGAN import run_cgan, create_final_dict_from_experiments
from financial_time_series_generation.nodes.STS import run_sts

#from financial_time_series_generation.nodes.TimeGAN import generate_synthetic_timegan_cols
from financial_time_series_generation.nodes.TimeGAN_convert import save_min_max_for_timegan, inverse_transform_synthetic_data_timegan, downsample_sequences

from financial_time_series_generation.nodes.cGAN import generate_synthetic_cgan

from financial_time_series_generation.nodes.classification import make_features, train_catboost
from financial_time_series_generation.nodes.transformer_model import train_transformer

import subprocess
import pickle
import os

def run_timegan():
    """Runs the TimeGAN script in the TensorFlow 1.15 environment."""
    print("Running TimeGAN in kedro_tf1_env")  # Add a print statement for debugging
    python_path = "/home/tinaz/my_projects/time-series-generation-kedro/kedro_tf1_env/bin/python"
    script_path = "/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation/src/financial_time_series_generation/run_timegan.py"
    subprocess.run([python_path, script_path])

     # Now load the generated synthetic data
    synthetic_data_path = "/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation/data/05_synthetic_data/timegan_synthetic_paral_20.pkl"
    
    # Load the synthetic data pickle file
    if os.path.exists(synthetic_data_path):
        with open(synthetic_data_path, "rb") as f:
            synthetic_data = pickle.load(f)
        return synthetic_data  # Return the synthetic data
    else:
        raise FileNotFoundError(f"Synthetic data file not found at {synthetic_data_path}")

def run_timegan_60():
    """Runs the TimeGAN script in the TensorFlow 1.15 environment."""
    print("Running TimeGAN in kedro_tf1_env")  # Add a print statement for debugging
    python_path = "/home/tinaz/my_projects/time-series-generation-kedro/kedro_tf1_env/bin/python"
    script_path = "/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation/src/financial_time_series_generation/run_timegan_60.py"
    subprocess.run([python_path, script_path])

     # Now load the generated synthetic data
    synthetic_data_path = "/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation/data/05_synthetic_data/timegan_synthetic_paral_60.pkl"
    
    # Load the synthetic data pickle file
    if os.path.exists(synthetic_data_path):
        with open(synthetic_data_path, "rb") as f:
            synthetic_data = pickle.load(f)
        return synthetic_data  # Return the synthetic data
    else:
        raise FileNotFoundError(f"Synthetic data file not found at {synthetic_data_path}")
    
def create_multiple_catboost_nodes(synthetic_datasets):
    nodes = []
    real_results_saved = False  # Flag to ensure it's set only once
    
    for i, synthetic_data in enumerate(synthetic_datasets):
        # If it's the first node, set real_results_saved to True
        if not real_results_saved:
            real_results_saved = True  # Set the flag to True for the first time
        
        nodes.append(
            node(
                func=train_catboost,
                inputs=["orig_data_features", synthetic_data, real_results_saved],  # Include the flag here
                outputs=[f"catboost_results_{i}"],
                name=f"catboost_node_{i}",
            )
        )
    
    return nodes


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
    visibility_graphs_20 = node(
        func=create_graphs, 
        inputs=["sliced_data_20", "params:natural_visibility_strategy"],
        outputs="visibility_graphs_dict_20", 
        name="create_visibility_graphs_20"
    )
    
    visibility_graphs_60 = node(
        func=create_graphs, 
        inputs=["sliced_data_260", "params:natural_visibility_strategy"],
        outputs="visibility_graphs_dict_60", 
        name="create_visibility_graphs_60"
    )

    horizontal_visibility_graphs_20 = node(
        func=create_graphs, 
        inputs=["sliced_data_20", "params:horizontal_visibility_strategy"],
        outputs="horizontal_visibility_graphs_dict_20", 
        name="create_horizontal_visibility_graphs_20"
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

    multigraph_to_timeseries_20_node = node(
        func=multigraphs_to_timeseries,
        inputs=["visibility_multigraphs_dict_20","ticker_map"],
        outputs="ts2g2_visibility_multigraphs_synthetic_data_20",
        name="multigraph_to_timeseries_20"
    )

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

    # ====================== TIMEGAN =============================================================
    syntetic_timegan_20 = node(
        func=generate_synthetic_timegan,
        inputs="sliced_data_20",  # Input data to the node
        outputs=None,  # No output, as the data is saved directly in the function
        name="generate_synthetic_timegan_node",
    )

    syntetic_timegan_20_paral = node(
        func=run_timegan,
        inputs=None,
        outputs="timegan_synthetic_data_20",
        name="generate_synthetic_timegan_paral_node",
    )

    save_min_max_timegan = node(
                func=save_min_max_for_timegan,
                inputs=["sliced_data_20", "params:min_max_path"],
                outputs=None,
                name="save_min_max_node",
    )

    inverse_transofrem_timegan = node(
                func=inverse_transform_synthetic_data_timegan,
                inputs=["timegan_synthetic_data_20", "params:min_max_path"],
                outputs="timegan_synthetic_original_scale",
                name="inverse_transform_timegan_node",
    )

    downsample_timegan = node(
                func=downsample_sequences,
                inputs=["timegan_synthetic_original_scale","params:downsample_int"],
                outputs="downsampled_timegan_synthetic_data",
                name="downsample_timegan_data_node",
    )

    syntetic_timegan_60_paral = node(
        func=run_timegan_60,
        inputs=None,
        outputs="timegan_synthetic_data_60",
        name="generate_synthetic_timegan_paral_60_node",
    )

    syntetic_cgan_20_paral = node(
        func=run_cgan,
        inputs=dict(window_size="params:window_size_20"),
        outputs="cgan_synthetic_data_20",
        name="generate_synthetic_cgan_paral_node",
    )

    create_final_dict_cgan = node(
        func=create_final_dict_from_experiments,
        inputs=dict(experiments_folder="params:cgan_experiments", save_folder="params:save_folder"),
        outputs="cgan_synthetic_data_20_final",
        name="create_final_dict_cgan",
    )

    syntetic_cgan_60_paral = node(
        func=run_cgan,
        inputs=dict(window_size="params:window_size_60"),
        outputs="cgan_synthetic_data_60",
        name="generate_synthetic_cgan_paral_60_node",
    )

    syntetic_sts_20_paral = node(
        func=run_sts,
        inputs=dict(window_size="params:window_size_20"),
        outputs="sts_synthetic_data_20",
        name="generate_synthetic_sts_paral_node",
    )

    tsne_plot_node_timegan = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:timegan_synthetic_data_path"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="timegan_tsne_plot",
    )

    syntetic_cgan_20 = node(
        func=generate_synthetic_cgan,
        inputs="sliced_data_20",  # Input data to the node
        outputs=None,  # No output, as the data is saved directly in the function
        name="generate_synthetic_cgan_node",
    )

    # ============ ts2g2 method graphs to timeseries + tSNE plots =========================================================
    # NATURAL VISIBILITY
    graph_to_timeseries_20_node = node(
        func=graphs_to_timeseries,
        inputs="visibility_graphs_dict_20",
        outputs="ts2g2_synthetic_data_20",
        name="graph_to_timeseries_20"
    )

    tsne_plot_node_ts2g2_20 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:ts2g2_synthetic_data_path",  "params:ts2g2_tsne_save_path_20"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_tsne_plot_20",
    )

    graph_to_timeseries_60_node = node(
        func=graphs_to_timeseries,
        inputs="visibility_graphs_dict_60",
        outputs="ts2g2_synthetic_data_60",
        name="graph_to_timeseries_60"
    )

    tsne_plot_node_ts2g2_60 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_60", "params:ts2g2_synthetic_data_path_60",  "params:ts2g2_tsne_save_path_60"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_tsne_plot_60",
    )
    # HORIZONTAL VISIBILITY
    horizontal_graph_to_timeseries_20_node = node(
        func=graphs_to_timeseries,
        inputs="horizontal_visibility_graphs_dict_20",
        outputs="ts2g2_horizontal_synthetic_data_20",
        name="horizontal_graph_to_timeseries_20"
    )

    horizontal_tsne_plot_node_ts2g2_20 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:ts2g2_horizontal_synthetic_data_path",  "params:ts2g2_horizontal_tsne_save_path_20"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_horizontal_tsne_plot_20",
    )
    horizontal_graph_to_timeseries_60_node = node(
        func=graphs_to_timeseries,
        inputs="horizontal_visibility_graphs_dict_60",
        outputs="ts2g2_horizontal_synthetic_data_60",
        name="horizontal_graph_to_timeseries_60"
    )

    horizontal_tsne_plot_node_ts2g2_60 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_60", "params:ts2g2_horizontal_synthetic_data_path_60",  "params:ts2g2_horizontal_tsne_save_path_60"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_horizontal_tsne_plot_60",
    )

    # ORDINAL PARTITION
    ordinal_graph_to_timeseries_20_node = node(
        func=graphs_to_timeseries,
        inputs=["ordinal_partition_graphs_dict_20", "params:ordinal_part"],
        outputs="ts2g2_ordinal_synthetic_data_20",
        name="ordinal_graph_to_timeseries_20"
    )

    ordinal_tsne_plot_node_ts2g2_20 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:ts2g2_ordinal_synthetic_data_path",  "params:ts2g2_ordinal_tsne_save_path_20"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_ordinal_tsne_plot_20",
    )
    ordinal_graph_to_timeseries_60_node = node(
        func=graphs_to_timeseries,
        inputs="ordinal_partition_graphs_dict_60",
        outputs="ts2g2_ordinal_synthetic_data_60",
        name="ordinal_graph_to_timeseries_60"
    )

    ordinal_tsne_plot_node_ts2g2_60 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_60", "params:ts2g2_ordinal_synthetic_data_path_60",  "params:ts2g2_ordinal_tsne_save_path_60"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_ordinal_tsne_plot_60",
    )
    # QUANTILE
    quantile_graph_to_timeseries_20_node = node(
        func=graphs_to_timeseries,
        inputs=["quantile_graphs_dict_20","params:ordinal_no", "params:quantile"],
        outputs="ts2g2_quantile_synthetic_data_20",
        name="quantile_graph_to_timeseries_20"
    )
# ======================== DTW =======================================================================================
    dtw_distances = node(
            func=compute_dtw_distances,
            inputs="stock_data",
            outputs={"dtw_matrix": "dtw_distances", "dtw_pairs": "dtw_most_similar_pairs"},
            name="dtw_calculation_node",
    )

    plot_most_similar_node = node(
        func=plot_most_similar_dtw,
        inputs=["dtw_most_similar_pairs", "stock_data", "params:num_to_plot", "params:plot_output_path", 
                "params:annotations", "params:important_dates", "params:highlight_periods", "params:filtering_dtw"],
        outputs=None,
        name="plot_most_similar_dtw_node"
    )

    plot_original_synthetic_ts2g2_20 =  node(
        func=plot_original_vs_synthetic,
        inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:ticker", "params:segments", "params:filtering", "params:save_path"],
        outputs=None,
        name="plot_orig_synth_ts2g2_20_node"
    )

    # ============ FEATURE DATAFRAMES ==================================================
    # Whole
    make_features_orig = node( 
        func = make_features,
        inputs=["sliced_data_dict_20", "params:make_features_false_filter.filter"],
        outputs= "orig_data_features",
        name= "make_features_orig_20"
    )
    # 255
    make_features_orig_filtered = node( 
        func = make_features,
        inputs=["sliced_data_dict_20", "params:make_features_true_filter.filter"],
        outputs= "orig_data_features_filtered",
        name= "make_features_orig_20_filtered"
    )

    # Whole
    make_features_ts2g2_20 = node( 
        func = make_features,
        inputs=["ts2g2_synthetic_data_20", "params:make_features_false_filter.filter"],
        outputs= "ts2g2_data_features",
        name= "make_features_ts2g2_20"
    )
    # 255
    make_features_ts2g2_20_filtered = node( 
        func = make_features,
        inputs=["ts2g2_synthetic_data_20", "params:make_features_true_filter.filter"],
        outputs= "ts2g2_data_features_filtered",
        name= "make_features_ts2g2_20_filtered"
    )
    # Whole 
    make_features_timegan = node( 
        func = make_features,
        inputs=["downsampled_timegan_synthetic_data", "params:make_features_false_filter.filter"],
        outputs= "timegan_data_features",
        name= "make_features_timegan"
    )
    # 255
    make_features_timegan_filtered = node( 
        func = make_features,
        inputs=["downsampled_timegan_synthetic_data", "params:make_features_true_filter.filter"],
        outputs= "timegan_data_features_filtered",
        name= "make_features_timegan_filtered"
    )
    #255
    make_features_cgan = node( 
        func = make_features,
        inputs=["cgan_synthetic_data_20_final", "params:make_features_false_filter.filter"],
        outputs= "cgan_data_features",
        name= "make_features_cgan"
    )
    # 255
    make_features_sts = node( 
        func = make_features,
        inputs=["sts_synthetic_data_20", "params:make_features_false_filter.filter"],
        outputs= "sts_data_features",
        name= "make_features_sts"
    )

    # ============ CLASSIFICATIONS ==================================================

    # Only for 255 tickers
    ts2g2_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "ts2g2_data_features_filtered" , "params:save_real_results"],  # We save also results for original data
                outputs="ts2g2_catboost_results",
                name="ts2g2_classification_node",
            )
    timegan_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "timegan_data_features_filtered" , "params:no_save_real_results"],  # We dont save results for original data
                outputs="timegan_catboost_results",
                name="timegan_classification_node",
            )
    
    cgan_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "cgan_data_features" , "params:no_save_real_results"],  # We dont save results for original data
                outputs="cgan_catboost_results",
                name="cgan_classification_node",
            )
    
    sts_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "sts_data_features" , "params:no_save_real_results"],  # We dont save results for original data
                outputs="sts_catboost_results",
                name="sts_classification_node",
            )
    # ======================== TRANSFORMER CLASSIFICATIONS ===================================================
    ts2g2_transformer = node(
                func=train_transformer,
                inputs=["sliced_data_dict_20", "ts2g2_synthetic_data_20" , "params:make_features_true_filter.filter","params:save_real_results" ],  
                outputs="ts2g2_transformer_results",
                name="ts2g2_transformer_node",
            )
    timegan_transformer  = node(
                func=train_transformer,
                inputs=["sliced_data_dict_20", "downsampled_timegan_synthetic_data" , "params:make_features_true_filter.filter", "params:no_save_real_results"],  
                outputs="timegan_transformer_results",
                name="timegan_transformer_node",
            )
    
    cgan_transformer = node(
                func=train_transformer,
                inputs=["sliced_data_dict_20", "cgan_synthetic_data_20_final" , "params:make_features_true_filter.filter","params:no_save_real_results"],  
                outputs="cgan_transformer_results",
                name="cgan_transformer_node",
            )
    
    sts_transformer  = node(
                func=train_transformer,
                inputs=["sliced_data_dict_20", "sts_synthetic_data_20" , "params:make_features_true_filter.filter", "params:no_save_real_results"],  
                outputs="sts_transformer_results",
                name="sts_transformer_node",
            )

    
    # Return the pipeline with the node included
    return Pipeline([fetch_stock_data_node, 
                     slice_data_node_20, 
                     sliced_to_dict_20,
                     slice_data_node_60, 
                     sliced_to_dict_60,
                     visibility_graphs_20,  
                     visibility_graphs_60, 
                     horizontal_visibility_graphs_20,
                     horizontal_visibility_graphs_60,
                     ordinal_partition_graphs_20,
                     ordinal_partition_graphs_60,
                     quantile_graphs_20,
                     visibility_multigraphs_20,
                     multigraph_to_timeseries_20_node,
                     save_graphs_20, 
                     save_graphs_segments_20, 
                     save_ordinal_partition_graphs_20,
                     save_graphs_60,save_graphs_segments_60, 
                     syntetic_timegan_20, 
                     tsne_plot_node_timegan,
                     syntetic_cgan_20, 
                     graph_to_timeseries_20_node, 
                     tsne_plot_node_ts2g2_20, 
                     graph_to_timeseries_60_node, 
                     tsne_plot_node_ts2g2_60, 
                     horizontal_graph_to_timeseries_20_node,
                     horizontal_tsne_plot_node_ts2g2_20,
                     horizontal_graph_to_timeseries_60_node,
                     horizontal_tsne_plot_node_ts2g2_60,
                     ordinal_graph_to_timeseries_20_node,
                     ordinal_tsne_plot_node_ts2g2_20,
                     ordinal_graph_to_timeseries_60_node,
                     ordinal_tsne_plot_node_ts2g2_60,
                     quantile_graph_to_timeseries_20_node,
                     dtw_distances, 
                     plot_most_similar_node, 
                     plot_original_synthetic_ts2g2_20,
                     syntetic_timegan_20_paral, 
                     syntetic_timegan_60_paral,
                     syntetic_cgan_20_paral,
                     create_final_dict_cgan,
                     syntetic_cgan_60_paral,
                     syntetic_sts_20_paral,
                     save_min_max_timegan,
                     inverse_transofrem_timegan,
                     downsample_timegan,
                     make_features_orig,
                     make_features_orig_filtered,
                     make_features_ts2g2_20,
                     make_features_ts2g2_20_filtered,
                     make_features_timegan,
                     make_features_timegan_filtered,
                     make_features_cgan,
                     make_features_sts,
                     ts2g2_classification,
                     timegan_classification,
                     cgan_classification,
                     sts_classification,
                     ts2g2_transformer,
                     timegan_transformer,
                     cgan_transformer,
                     sts_transformer
                     ])
