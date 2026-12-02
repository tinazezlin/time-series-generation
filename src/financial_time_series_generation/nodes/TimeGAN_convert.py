import numpy as np
from typing import Dict, List
import pickle
import os
from pathlib import Path
import pandas as pd
from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
import ast


# Project root, derived from this file's location (src/<pkg>/nodes/<file> -> up 3).
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def load_sliced_data(window_size):
    """Load sliced_data_{window_size} from Kedro's data directory.

    Reads the pickle file produced by data_preprocessing
    (data/03_sliced_data/sliced_data_{ws}.pkl).
    """
    pkl_path = f"{project_path}/data/03_sliced_data/sliced_data_{window_size}.pkl"
    if os.path.exists(pkl_path):
        return pd.read_pickle(pkl_path)
    raise FileNotFoundError(
        f"Could not find sliced_data_{window_size} at {pkl_path}. "
        f"Run the data_preprocessing pipeline first."
    )

def safe_eval(val):
    """Safely evaluates string representations of lists and handles NaNs properly."""
    if isinstance(val, str):
        try:
            val = val.replace("nan", "None")  # Handle NaN values
            return ast.literal_eval(val)
        except (SyntaxError, ValueError):
            return np.nan  # Return NaN if parsing fails
    return val


def save_min_max_for_timegan(sliced_data: pd.DataFrame, save_path: str) -> None:
    """
    Save the min-max values of each column in the real data after preprocessing like TimeGAN.

    Args:
        sliced_data (pd.DataFrame): Original time-series dataset.
        seq_len (int): Sequence length for slicing.
        save_path (str): Path to save the min-max values.
    """
    min_max_dict = {}

    sliced_data = sliced_data.drop(columns=['Date', 'Date_Sequence'], errors='ignore')

    for column in sliced_data.columns:
        data = sliced_data[column].apply(safe_eval)  # Convert string lists to lists
        array_of_arrays = np.array(data.dropna().tolist(), dtype=object)  # Convert to numeric format

        valid_windows = []
        for window in array_of_arrays:
            numeric_window = np.array(window, dtype=np.float32)
            if not np.isnan(numeric_window).any():
                valid_windows.append(numeric_window)

        valid_windows = np.array(valid_windows)

        if valid_windows.size == 0:
            print(f"Skipping {column} due to no valid data.")
            continue

        # Extract min-max values from valid sequences
        min_val = np.min(valid_windows)
        max_val = np.max(valid_windows)

        min_max_dict[column] = {"min": min_val, "max": max_val}

    # Save to pickle file
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(min_max_dict, f)

    print(f"Min-max values saved to {save_path}")


def inverse_transform_synthetic_data_timegan(
    synthetic_data: dict, min_max_path: str
) -> dict:
    """
    Reverse the Min-Max scaling for synthetic data using saved min-max values (TimeGAN format).

    Args:
        synthetic_data (dict): Dictionary where keys are column names and values are synthetic time series.
        min_max_path (str): Path to the saved min-max values.

    Returns:
        dict: Dictionary with synthetic data transformed back to original scale.
    """
    # Load min-max values
    with open(min_max_path, "rb") as f:
        min_max_dict = pickle.load(f)

    original_scale_synthetic_results = {}

    for col, synthetic_values in synthetic_data.items():
        if col not in min_max_dict:
            print(f"Skipping column {col}, no min-max values found.")
            continue

        min_val = min_max_dict[col]["min"]
        max_val = min_max_dict[col]["max"]

        # Reverse Min-Max Scaling
        original_scale_synthetic_results[col] = [
            (np.array(seq) * (max_val - min_val) + min_val).tolist()
            for seq in synthetic_values
        ]

    return original_scale_synthetic_results

#===================== DOWNSAMPLING =====================================================================================

def downsample_sequences(data: dict, num_samples: int) -> Dict:
    """
    Downsample sequences for each key in the dataset to a fixed number of samples.
    If a key has fewer sequences than `num_samples`, all sequences are kept.
    
    Args:
        data (Dict[str, List[List[float]]]): Dictionary where keys are tickers and values are lists of sequences.
        num_samples (int, optional): Number of sequences to retain per key. Default is 130.
    
    Returns:
        Dict: Downsampled dictionary with at most `num_samples` sequences per key.
    """
    downsampled_data = {}
    
    for col, sequences in data.items():
        num_available = len(sequences)
        
        if num_available > 0:
            num_to_sample = min(num_available, num_samples)  # Ensure we don't sample more than available
            sampled_indices = np.random.choice(num_available, num_to_sample, replace=False)
            downsampled_data[col] = [sequences[i] for i in sampled_indices]
        else:
            downsampled_data[col] = []  # Keep empty if no sequences exist
    
    return downsampled_data


def downsample_by_similarity(
    window_size: int,
    data: Dict[str, List[List[float]]],
    num_samples: int
) -> Dict[str, List[List[float]]]:
    """
    Downsample sequences for each ticker based on similarity to the original time series.
    Keeps the `num_samples` most similar sequences (using DTW).

    Args:
        window_size (int): Number of prices in one sequence.
        data (Dict[str, List[List[float]]]): Sliced sequences per ticker.
        num_samples (int): Number of sequences to keep.

    Returns:
        Dict[str, List[List[float]]]: Downsampled sequences per ticker.
    """

    sliced_data = load_sliced_data(window_size)
    sliced_data = sliced_data.drop(columns=["Date", "Date_Sequence"], errors="ignore")

    # Evaluate and clean each column
    cleaned_data = {}
    for col in sliced_data.columns:
        cleaned_sequences = []
        for seq in sliced_data[col].dropna():
            try:
                parsed = safe_eval(seq) if isinstance(seq, str) else seq
                arr = np.array(parsed, dtype=np.float32)
                if not np.isnan(arr).any():
                    cleaned_sequences.append(arr.tolist())
            except Exception:
                continue
        cleaned_data[col] = cleaned_sequences

    downsampled_data = {}

    for ticker, sequences in data.items():
        full_series_raw = cleaned_data.get(ticker, [])

        # Flatten the full series to 1D float array
        flat_series = []
        for seq in full_series_raw:
            if isinstance(seq, list):
                flat_series.extend(seq)
        #if not flat_series or not sequences:
        if len(flat_series) == 0 or len(sequences) == 0:
            downsampled_data[ticker] = sequences
            continue

        full_series = np.array(flat_series, dtype=np.float32)

        # Compute DTW distance between each sequence and the full_series
        distances = []
        for seq in sequences:
            try:
                distance, _ = fastdtw(seq, full_series, dist=euclidean)
                distances.append(distance)
            except Exception:
                distances.append(np.inf)  # If DTW fails, treat as far away

        # Sort and select most similar sequences
        sorted_indices = np.argsort(distances)
        num_to_keep = min(len(sequences), num_samples)
        selected_sequences = [sequences[i] for i in sorted_indices[:num_to_keep]]
        downsampled_data[ticker] = selected_sequences

    return downsampled_data
