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
from financial_time_series_generation.nodes.STS import run_sts, filter_synthetic_data

#from financial_time_series_generation.nodes.TimeGAN import generate_synthetic_timegan_cols
from financial_time_series_generation.nodes.TimeGAN_convert import save_min_max_for_timegan, inverse_transform_synthetic_data_timegan, downsample_sequences, downsample_by_similarity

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


def create_pipeline(**kwargs) -> Pipeline:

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

    syntetic_timegan_20_runtime = node(
        func=run_timegan,
        inputs=None,
        outputs="timegan_synthetic_data_20_filtered",
        name="generate_synthetic_timegan_runtime_node",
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
    
    downsample_timegan_similarity = node(
                func=downsample_by_similarity,
                inputs=["params:window_size_20", "timegan_synthetic_original_scale","params:downsample_int"],
                outputs="downsampled_similarity_timegan_synthetic_data",
                name="downsample_similarity_timegan_data_node",
    )
    
    syntetic_timegan_20_160 = node(
        func=filter_synthetic_data,
        inputs= ["downsampled_timegan_synthetic_data", "params:filter_tickers_160" ],
        outputs="timegan_synthetic_data_20_160",
        name="filter_synthetic_timegan_paral_node_160",
    )

    syntetic_timegan_60_paral = node(
        func=run_timegan_60,
        inputs=None,
        outputs="timegan_synthetic_data_60",
        name="generate_synthetic_timegan_paral_60_node",
    )
    
    # ================= cGAN ============================================================================

    syntetic_cgan_20_paral = node(
        func=run_cgan,
        inputs=dict(window_size="params:window_size_20"),
        outputs="cgan_synthetic_data_20",
        name="generate_synthetic_cgan_paral_node",
    )

    syntetic_cgan_20_runtime = node(
        func=run_cgan,
        inputs=dict(window_size="params:window_size_20"),
        outputs="cgan_synthetic_data_20_filtered",
        name="generate_synthetic_cgan_runtime_node",
    )

    syntetic_cgan_20_runtime = node(
        func=run_cgan,
        inputs=dict(window_size="params:window_size_20"),
        outputs="cgan_synthetic_data_20_filtered_160",
        name="generate_synthetic_cgan_160_node",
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

    syntetic_sts_20_paral_160 = node(
        func=filter_synthetic_data,
        inputs= ["sts_synthetic_data_20", "params:filter_tickers_160" ],
        outputs="sts_synthetic_data_20_160",
        name="filter_synthetic_sts_paral_node_160",
    )

    downsample_diffusionTS = node(
                func=downsample_sequences,
                inputs=["diffusionTS_synthetic_data_20_160","params:downsample_int"],
                outputs="diffusionTS_synthetic_data_downsampled_20_160",
                name="downsample_diffusionTS_data_node",
    )

    downsample_similarity_diffusionTS = node(
                func=downsample_by_similarity,
                inputs=["params:window_size_20", "diffusionTS_synthetic_data_20_160","params:downsample_int"],
                outputs="diffusionTS_synthetic_data_downsampled_similarity_20_160",
                name="downsample_similarity_diffusionTS_data_node",
    )
    
    # Return the pipeline with the node included
    return Pipeline([
                     syntetic_timegan_20, 
                     syntetic_timegan_20_paral, 
                     syntetic_timegan_20_runtime,
                     syntetic_timegan_60_paral,
                     syntetic_timegan_20_160,
                     syntetic_cgan_20_paral,
                     syntetic_cgan_20_runtime,
                     create_final_dict_cgan,
                     syntetic_cgan_60_paral,
                     syntetic_sts_20_paral,
                     syntetic_sts_20_paral_160,
                     save_min_max_timegan,
                     inverse_transofrem_timegan,
                     downsample_timegan,
                     downsample_timegan_similarity,
                     downsample_diffusionTS,
                     downsample_similarity_diffusionTS
                     ])
