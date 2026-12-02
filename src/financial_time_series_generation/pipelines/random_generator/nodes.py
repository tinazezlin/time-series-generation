import pandas as pd
import time
import numpy as np
from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval
from datetime import datetime
import os
import json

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

def generate_random_from_sliced(sliced_df: pd.DataFrame, column: str, log_file_path= None):
    """Generates random permutations of a time series window for a specific column."""
    print(f"Random time series for column: {column}")

    assert column in sliced_df.columns, f"Column '{column}' not found in DataFrame"

    start_time = time.time()

    windows = [np.array(safe_eval(row[column]), dtype=np.float32) for _, row in sliced_df.iterrows()]
    # Generate random sequences
    synthetic_forecasts = [
        np.random.permutation(window).reshape(1, -1)  # shape (1, 20)
        for window in windows
    ]

    elapsed_time = time.time() - start_time  
    
    # Log execution time for this column
    if log_file_path:
        log_runtime(log_file_path, column, elapsed_time)

    return column, np.array(synthetic_forecasts)


def random_generator_cols(sliced_data: pd.DataFrame) -> dict:
    """
    Generate synthetic time series sequences by randomly shuffling each input window of real data.

    Args:
        sliced_data (pd.DataFrame): A DataFrame where each column contains serialized sequences 
                                    (as strings) of fixed-length windows (e.g., 20 time steps) 
                                    representing time series data for different financial assets.

    Returns:
        dict: A dictionary where each key is a column name (i.e., a ticker symbol) and the value 
              is a NumPy array of randomly shuffled sequences (shape: [n_windows, window_size]).
    """
    

    # Project-relative path (kedro runs from the project root). Ensure the
    # runtime/ directory exists so log_runtime() can write to it.
    log_file_path = "data/05_synthetic_data/runtime/random_runtime_log.json"
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)

    # Drop unnecessary columns
    #sliced_data = sliced_data.drop(columns=['Date', 'Date_Sequence'], errors='ignore')

    synthetic_results = {}

    for col in sliced_data.columns:
        try:
            col, synthetic_data = generate_random_from_sliced(sliced_data, col, log_file_path=log_file_path)
            if synthetic_data is not None:
                synthetic_results[col] = synthetic_data
        except Exception as e:
            print(f"Error processing column {col}: {e}")
            continue  # Skip this column and move to the next one
            

    return synthetic_results