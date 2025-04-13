import numpy as np
import tsgm
import matplotlib.pyplot as plt
import pandas as pd
from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval

import pickle
import numpy as np

# For new timegan approach
#from metrics.viualisation_matrics import visualisation

def generate_tsne_plot(sliced_data: pd.DataFrame, synthetic_data_path: str, save_path: str = "data/08_reporting/tsne_plot.png") -> None:
    """
    Generate a t-SNE plot comparing original and synthetic time series.

    Args:
        sliced_data (pd.DataFrame): Original sliced time series data.
        synthetic_data_path (str): Path to the saved synthetic data (either .npy or .pkl file).
        save_path (str): Path to save the generated t-SNE plot. Defaults to "data/08_reporting/tsne_plot.png".
    """
    sliced_data = sliced_data.drop(columns=['Date', 'Date_Sequence'])

    # Apply the safe_eval function to all columns
    for column in sliced_data.columns:
        # Only apply it to columns that contain strings (skip numeric columns)
        sliced_data[column] = sliced_data[column].apply(lambda x: safe_eval(x) if isinstance(x, str) else x)
    
    # Ensure data is in expected format
    array_of_arrays = np.array(sliced_data.values.flatten().tolist())
    windows = np.expand_dims(array_of_arrays, axis=-1)

    wind_len = windows.shape[1]

    # Remove windows containing NaN values
    valid_windows = []
    for window in array_of_arrays:
        if not np.any(np.isnan(window)):  # Check if any NaN is present in the window
            valid_windows.append(window)

    # Convert the valid windows back to a numpy array and reshape
    valid_windows = np.array(valid_windows)
    windows = np.expand_dims(valid_windows, axis=-1)

    # Load synthetic data (either .npy or .pkl)
    if synthetic_data_path.endswith('.npy'):
        synthetic_data_original_scale = np.load(synthetic_data_path)
    elif synthetic_data_path.endswith('.pkl'):
        with open(synthetic_data_path, 'rb') as f:
            synthetic_data_original_scale = pickle.load(f)

            # Extract and reshape the pickle data
            transformed_data = []

            # Iterate over each item in the dictionary
            for key, value in synthetic_data_original_scale.items():
                # Convert each list of lists into a NumPy array with shape (20, 1)
                value_array = np.array(value)  # Ensure it's a numpy array
                reshaped_value = value_array.reshape(-1, 1)  # Reshape to (20, 1)
                transformed_data.append(reshaped_value)

            stacked_data = np.vstack(transformed_data)
            synthetic_data_original_scale = stacked_data.reshape(-1, wind_len, 1)
    else:
        raise ValueError(f"Unsupported file format: {synthetic_data_path}. Please provide a .npy or .pkl file.")

    # Ensure the original and synthetic data have the same shape
    if synthetic_data_original_scale.shape[1:] != windows.shape[1:]:
        raise ValueError(f"Shape mismatch: original {windows.shape}, synthetic {synthetic_data_original_scale.shape}")

    # Generate t-SNE plot
    palette = {"hist": "blue", "gen": "yellow"}
    tsgm.utils.visualize_tsne_unlabeled(
        X_gen=synthetic_data_original_scale,
        X=windows,
        perplexity=10,
        markersize=10,
        alpha=0.3,
        palette=palette
    )

    # Save the plot
    plt.savefig(save_path)
    plt.close()

