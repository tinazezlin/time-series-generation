import numpy as np
import pandas as pd
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import time
import json
import multiprocessing
from joblib import Parallel, delayed
from datetime import datetime


# Project root, derived from this file's location (src/<pkg>/nodes/STS.py -> up 3).
# Avoids hardcoded absolute paths that only existed on the original author's machine.
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


class Dataset:
    def __init__(self, X):
        self.X = X
        self.shape = (1, X.shape[0])


def log_runtime(log_file_path, column, elapsed_time):
    """Logs execution time for a single column."""
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    runtime_data = {}

    if os.path.exists(log_file_path):
        with open(log_file_path, "r") as f:
            runtime_data = json.load(f)

    # Append time for this column
    runtime_data.setdefault("column_runtimes", []).append(
        {"column": column, "runtime_sec": round(elapsed_time, 2), "timestamp": timestamp}
    )

    # Save updated log
    with open(log_file_path, "w") as f:
        json.dump(runtime_data, f, indent=4)


def train_sts(window, num_variational_steps, steps_forw, num_samples):
    import tsgm
    import tensorflow_probability as tfp
    ds_train = Dataset(X=window.reshape(1, -1))
    observed_time_series = ds_train.X.reshape(-1, 1).astype("float32")

    # Simpler model: Remove seasonal component
    DEFAULT_TREND = tfp.sts.Autoregressive(order=1, observed_time_series=observed_time_series)
    #DEFAULT_TREND = tfp.sts.LocalLinearTrend()
    DEFAULT_YEARLY_SEASONAL = tfp.sts.Seasonal(num_seasons=5, observed_time_series=observed_time_series)
    MODEL = tfp.sts.Sum([DEFAULT_TREND, DEFAULT_YEARLY_SEASONAL])

    # Train STS on the current window
    sts_model = tsgm.models.sts.STS(model=MODEL)
    sts_model.train(ds_train, num_variational_steps=num_variational_steps, steps_forw=steps_forw)

    # Generate forecast
    return sts_model.generate(num_samples)

def generate_synthetic_sts_from_sliced(sliced_df: pd.DataFrame, column: str, save_dir: str,  num_variational_steps=150, steps_forw=20, num_samples=1, log_file_path= None):

    output_path = f"{save_dir}/{column}_synthetic.pkl"

    # Skip training if the column was already processed
    if os.path.exists(output_path):
        print(f"Skipping {column}, already processed.")
        with open(output_path, "rb") as f:
            return column, pickle.load(f)

    print(f"Training STS for column: {column}")

    from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval

    assert column in sliced_df.columns, f"Column '{column}' not found in DataFrame"

    start_time = time.time()

    windows = [np.array(safe_eval(row[column]), dtype=np.float32) for _, row in sliced_df.iterrows()]
    
    # Parallel processing. Reserve 1 core by default (matching the convention
    # already used by TimeGAN_torch/cGAN_torch's num_jobs=cpu_count()-1) so STS
    # doesn't fully starve other jobs or make the SSH session unresponsive.
    # Override with STS_NUM_JOBS=<n> if cpu_count()-1 is still too aggressive
    # (each worker is a full process running TFP variational inference --
    # heavier per-worker than the TimeGAN/cGAN threads, so on a lower-core-count
    # or memory-constrained box you may want fewer than cpu_count()-1):
    #   STS_NUM_JOBS=4 kedro run --pipeline sts
    env_override = os.environ.get("STS_NUM_JOBS")
    default_cores = max(1, multiprocessing.cpu_count() - 1)
    num_cores = min(int(env_override) if env_override else default_cores, len(windows))
    synthetic_forecasts = Parallel(n_jobs=num_cores)(delayed(train_sts)(window, num_variational_steps, steps_forw, num_samples) for window in windows)

    elapsed_time = time.time() - start_time  

    # Save the synthetic data for this column
    with open(output_path, "wb") as f:
        pickle.dump(np.array(synthetic_forecasts), f)
    
    # Log execution time for this column
    if log_file_path:
        log_runtime(log_file_path, column, elapsed_time)

    return column, np.array(synthetic_forecasts)


def generate_synthetic_sts_cols(sliced_data: pd.DataFrame, window_size: int) -> dict:
    """
    Train STS separately for each column in sliced_data and generate synthetic time series.
    
    - Saves results per column inside `05_synthetic_data/sts_experiment_{window_size}`
    - Saves the final combined dictionary in `05_synthetic_data/`

    Args:
        sliced_data (pd.DataFrame): DataFrame containing time series slices.
        window_size (int): The slicing window size (e.g., 20, 60).

    Returns:
        dict: Dictionary where keys are ticker names, and values are lists of synthetic sequences.
    """
    
    # Create separate folder for each window size
    experiment_name = f"sts_experiment_{window_size}"
    save_dir = f"{project_path}/data/05_synthetic_data/{experiment_name}"
    os.makedirs(save_dir, exist_ok=True)

    log_file_path = f"{project_path}/data/05_synthetic_data/sts_runtime_log.json"

    # Drop unnecessary columns
    #sliced_data = sliced_data.drop(columns=['Date', 'Date_Sequence'], errors='ignore')

    synthetic_results = {}

    for col in sliced_data.columns:
        try:
            col, synthetic_data = generate_synthetic_sts_from_sliced(sliced_data, col, save_dir, log_file_path=log_file_path)
            if synthetic_data is not None:
                synthetic_results[col] = synthetic_data
        except Exception as e:
            print(f"Error processing column {col}: {e}")
            continue  # Skip this column and move to the next one
            
    # Save the final combined dictionary in `05_synthetic_data/`
    final_output_path = f"{project_path}/data/05_synthetic_data/sts_synthetic_paral_{window_size}.pkl"

    if synthetic_results:
        print(f"Saving final synthetic dataset with {len(synthetic_results)} keys.")
        with open(final_output_path, "wb") as f:
            pickle.dump(synthetic_results, f)
    else:
        print("No synthetic data to save!")
        
    return synthetic_results

def load_sliced_data(window_size):
    """Load sliced_data_{window_size} from Kedro's data directory."""
    file_path = f"{project_path}/data/03_sliced_data/sliced_data_{window_size}.pkl"
    if os.path.exists(file_path):
        return pd.read_pickle(file_path)
    else:
        raise FileNotFoundError(f"{file_path} not found! Ensure sliced_data_{window_size} is properly saved via data_preprocessing_only pipeline.")
    
def load_tickers(file_path):
    """Loads tickers from a saved file (either txt or json)."""
    if file_path.endswith(".txt"):
        with open(file_path, "r") as file:
            tickers = [line.strip() for line in file.readlines()]
    elif file_path.endswith(".json"):
        with open(file_path, "r") as file:
            tickers = json.load(file)
    else:
        raise ValueError("Unsupported file format. Use .txt or .json")
    
    return set(tickers)  # Convert to set for fast lookup


def run_sts(window_size, filter_tickers: int = None):
    """Run STS training for all columns, logging execution time per column and total runtime."""
    print(f"Running STS for window size {window_size}")

    log_file_path = f"{project_path}/data/05_synthetic_data/sts_runtime_log.json"


    sliced_data = load_sliced_data(window_size)

    if filter_tickers:
        if filter_tickers == 250:
            tickers_file = "data/05_synthetic_data/tickers.txt"  # Change to tickers.json if needed
        else:
            tickers_file = "data/05_synthetic_data/tickers_160.txt"  # Change to tickers.json if needed
        saved_tickers = load_tickers(tickers_file)
        # Filter sliced data to only include saved tickers
        filtered_columns = [col for col in sliced_data.columns if col in saved_tickers]
        sliced_data = sliced_data[filtered_columns]

    total_start_time = time.time()  # Start timer for entire execution

    generate_synthetic_sts_cols(sliced_data, window_size)

    total_elapsed_time = time.time() - total_start_time  # Total runtime

    # Log total runtime
    log_runtime(log_file_path, f"total_window_{window_size}", total_elapsed_time)

    print(f"Total STS execution for window size {window_size} took {total_elapsed_time:.2f} seconds.")

    # Now load the generated synthetic data
    synthetic_data_path = f"{project_path}/data/05_synthetic_data/sts_synthetic_paral_{window_size}.pkl"
    
    if os.path.exists(synthetic_data_path):
        with open(synthetic_data_path, "rb") as f:
            synthetic_data = pickle.load(f)
        return synthetic_data  # Return the synthetic data
    else:
        raise FileNotFoundError(f"Synthetic data file not found at {synthetic_data_path}")
    

def filter_synthetic_data(synthetic_data: dict, filter_tickers: int = 160) -> dict:
    """
    Filters synthetic data based on a list of tickers in a text file.

    Parameters:
        synthetic_data (dict): Dictionary with ticker keys and associated data.
        filter_tickers (int): Number of tickers to filter by (e.g., 160 or 250). Determines which file to load.

    Returns:
        dict: Filtered synthetic data.
    """
    # Load tickers from the text file

    if filter_tickers:
        if filter_tickers == 250:
            tickers_file = "data/05_synthetic_data/tickers.txt"  # Change to tickers.json if needed
        else:
            tickers_file = "data/05_synthetic_data/tickers_160.txt"  # Change to tickers.json if needed
        
        saved_tickers = load_tickers(tickers_file)

    # Filter the dictionary
    filtered = {
        ticker: value
        for ticker, value in synthetic_data.items()
        if ticker in saved_tickers
    }

    return filtered
