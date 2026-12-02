import time
import os
import pickle
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import ast
from timegan import timegan  # Ensure this is correctly imported
#from financial_time_series_generation.nodes.STS import load_tickers
import json
import datetime

#====== window size ===============================
import sys

# Get window_size from command-line argument
if len(sys.argv) > 1:
    window_size = int(sys.argv[1])  # Convert argument to integer
else:
    raise ValueError("No window_size provided! Pass window_size as a command-line argument.")

print(f"Running TimeGAN with window_size = {window_size}")



# =================== Helper Functions ===================

def safe_eval(val):
    """Safely evaluates string representations of lists and handles NaNs properly."""
    if isinstance(val, str):
        try:
            val = val.replace("nan", "None")  # Handle NaN values
            return ast.literal_eval(val)
        except (SyntaxError, ValueError):
            return np.nan  # Return NaN if parsing fails
    return val


def MinMaxScaler(data):
    """Min-Max normalizer."""
    numerator = data - np.min(data, 0)
    denominator = np.max(data, 0) - np.min(data, 0)
    return numerator / (denominator + 1e-7)


def real_data_loading(data, seq_len):
    """Load and preprocess real-world datasets."""
    data = np.expand_dims(data, axis=-1)
    data = MinMaxScaler(data)
    
    temp_data = [data[i:i + seq_len] for i in range(0, len(data) - seq_len)]
    idx = np.random.permutation(len(temp_data))    
    return [temp_data[i] for i in idx]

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


# =================== TimeGAN Training ===================

# Project root, derived from this file's location (src/<pkg>/nodes/<file> -> up 3).
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def train_timegan_for_column(column, data, seq_len, save_dir):
    """Trains TimeGAN on a specific column and saves synthetic data."""
    
   # output_path = f"{save_dir}/{column}_synthetic.pkl"

    # Skip training if the column was already processed
   # if os.path.exists(output_path):
   #     print(f"Skipping {column}, already processed.")
   #     with open(output_path, "rb") as f:
   #         return column, pickle.load(f)

    print(f"Training TimeGAN for column: {column} (Window: {seq_len})")

    # Convert string lists to actual lists
    data = data.apply(safe_eval)
    array_of_arrays = np.array(data.dropna().tolist(), dtype=object)

    # Convert to numeric format and remove NaNs
    valid_windows = []
    for window in array_of_arrays:
        numeric_window = np.array(window, dtype=np.float32)  # Ensure conversion to floats
        if not np.isnan(numeric_window).any():  # Check for NaNs safely
            valid_windows.append(numeric_window)

    valid_windows = np.array(valid_windows)

    if valid_windows.size == 0:
        print(f"Skipping {column} due to no valid data.")
        return column, None

    # Preprocess data for TimeGAN
    processed_data = real_data_loading(valid_windows.flatten(), seq_len)

    parameters = {
        'module': 'gru', 
        'hidden_dim': 24, 
        'num_layer': 3, 
        'iterations': 1000, 
        'batch_size': 128
    }

    start = time.time()
    synthetic_data = timegan(processed_data, parameters)
    end = time.time()

    print(f"Elapsed time for {column}: {(end - start) / 60:.2f} min")

    # Save results immediately
   # with open(output_path, "wb") as f:
   #     pickle.dump(synthetic_data, f)

    return column, synthetic_data


def generate_synthetic_timegan_cols(sliced_data: pd.DataFrame, window_size: int) -> dict:
    """
    Train TimeGAN separately for each column in sliced_data and generate synthetic time series.
    
    - Saves results per column inside `05_synthetic_data/timegan_experiment_{window_size}`
    - Saves the final combined dictionary in `05_synthetic_data/`

    Args:
        sliced_data (pd.DataFrame): DataFrame containing time series slices.
        window_size (int): The slicing window size (e.g., 20, 60).

    Returns:
        dict: Dictionary where keys are ticker names, and values are lists of synthetic sequences.
    """

    # ===================JUST FOR TIME EXECUTION MEASURING=================================
    tickers_file = "data/05_synthetic_data/tickers.txt"  # Change to tickers.json if needed
    saved_tickers = load_tickers(tickers_file)

    # Filter sliced data to only include saved tickers
    filtered_columns = [col for col in sliced_data.columns if col in saved_tickers]
    sliced_data = sliced_data[filtered_columns]
    print(sliced_data)
    # =====================================================================================
    
    # Create separate folder for each window size
    experiment_name = f"timegan_experiment_{window_size}"
    save_dir = f"{project_path}/data/05_synthetic_data/{experiment_name}"
   # os.makedirs(save_dir, exist_ok=True)

    # Drop unnecessary columns
    sliced_data = sliced_data.drop(columns=['Date', 'Date_Sequence'], errors='ignore')

    synthetic_results = {}

    # Parallel execution for each column
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(train_timegan_for_column, col, sliced_data[col], window_size, save_dir): col 
                   for col in sliced_data.columns}

        for future in futures:
            col = futures[future]  # Get column name
            try:
                col, synthetic_data = future.result()
                if synthetic_data is not None:
                    synthetic_results[col] = synthetic_data
            except Exception as e:
                print(f"Error processing column {col}: {e}")
                continue  # Skip this column and move to the next one
            
    # Save the final combined dictionary in `05_synthetic_data/`
    final_output_path = f"{project_path}/data/05_synthetic_data/timegan_synthetic_paral_{window_size}.pkl"
    """ with open(final_output_path, "wb") as f:
        pickle.dump(synthetic_results, f)

    print(f"Final synthetic dataset saved: {final_output_path}") """
   # if len(synthetic_results) > 0:
   #     print(f"Saving final synthetic dataset with {len(synthetic_results)} keys.")
   #     with open(final_output_path, "wb") as f:
   #         pickle.dump(synthetic_results, f)
   # else:
   #     print("No synthetic data to save!")
        
    return synthetic_results


# =================== Load & Run ===================

def load_sliced_data(window_size):
    """Load sliced_data_{window_size} from Kedro's data directory."""
    file_path = f"{project_path}/data/03_sliced_data/sliced_data_{window_size}.pkl"
    if os.path.exists(file_path):
        return pd.read_pickle(file_path)
    else:
        raise FileNotFoundError(f"{file_path} not found! Ensure sliced_data_{window_size} is properly saved via data_preprocessing_only pipeline.")


if __name__ == "__main__":
    # Dynamically set the window size
   # window_size = 20  # Change this for different runs (e.g., 60)

    # Load sliced data
    sliced_data = load_sliced_data(window_size)
    # Start time tracking
    start_time = time.time()
   # start_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Run TimeGAN (train column-wise and save incrementally)
    generate_synthetic_timegan_cols(sliced_data, window_size)

    # End time tracking
    end_time = time.time()
   # end_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elapsed_minutes = (end_time - start_time) / 60

    # Create a dictionary to store the runtime info
    runtime_log = {
        "window_size": window_size,
    #    "start_time": start_timestamp,
    #    "end_time": end_timestamp,
        "elapsed_minutes": round(elapsed_minutes, 4)
    }

    # Set path and save JSON file
    log_dir = os.path.join("data", "05_synthetic_data", "runtime")
    os.makedirs(log_dir, exist_ok=True)

     # Runtime log filename
    #timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"timegan_runtime_{window_size}.json"
    log_path = os.path.join(log_dir, log_filename)

    # Save JSON log
    with open(log_path, "w") as f:
        json.dump(runtime_log, f, indent=4)

    print(f"Runtime log saved to: {log_path}") 
