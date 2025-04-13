import numpy as np
from typing import Dict
import pickle
import os
from pathlib import Path
import pandas as pd
from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval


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