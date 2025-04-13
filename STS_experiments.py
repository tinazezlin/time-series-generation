import pandas as pd
import numpy as np
import tsgm
import tensorflow_probability as tfp
import matplotlib.pyplot as plt


sliced = pd.read_csv('data/03_sliced_data/sliced_data_20.csv')


class Dataset:
    def __init__(self, X):
        self.X = X
        self.shape = (1, X.shape[0])  # Ensure single time series format

def safe_eval(x):
    try:
        return eval(x, {"nan": np.nan})
    except Exception as e:
        print(f"Error evaluating: {x}, {e}")
        return x  # Return the original value if there's an error

def generate_synthetic_sts_from_sliced(sliced_df: pd.DataFrame, column_name: str, num_variational_steps: int = 100, steps_forw: int = 20, num_samples: int = 1) -> np.ndarray:
    """
    Generates synthetic time series using STS model on non-overlapping sliced windows.

    :param sliced_df: DataFrame containing the sliced time series.
    :param column_name: Name of the column to process.
    :param num_variational_steps: Training steps for STS.
    :param steps_forw: Forecasting steps forward (20).
    :param num_samples: Number of synthetic time series per window.
    :return: Synthetic time series predictions.
    """
    assert column_name in sliced_df.columns, f"Column '{column_name}' not found in DataFrame"

    synthetic_forecasts = []

    for _, row in sliced_df.iterrows():
        window = np.array(safe_eval(row[column_name]), dtype=np.float32)  # Convert from string to list and cast to float
        ds_train = Dataset(X=window.reshape(1, -1))  # Convert to Dataset format
        
        # Define STS model
        observed_time_series = ds_train.X.reshape(-1, 1).astype("float32")

        DEFAULT_TREND = tfp.sts.Autoregressive(order=1, observed_time_series=observed_time_series)
       # DEFAULT_TREND = tfp.sts.LocalLinearTrend()
        DEFAULT_YEARLY_SEASONAL = tfp.sts.Seasonal(num_seasons=5, observed_time_series=observed_time_series)
        MODEL = tfp.sts.Sum([DEFAULT_TREND, DEFAULT_YEARLY_SEASONAL])

        # Train STS on the current window
        sts_model = tsgm.models.sts.STS(model=MODEL)
        sts_model.train(ds_train, num_variational_steps=num_variational_steps, steps_forw=steps_forw)

        # Forecast next 20 points
        synthetic_forecast = sts_model.generate(num_samples)
        synthetic_forecasts.append(synthetic_forecast)

        print('Done')

    return np.array(synthetic_forecasts)  # Shape: (num_windows, num_samples, 20)


synthetic_forecasts = generate_synthetic_sts_from_sliced(sliced, column_name="BAC")

# Reshape synthetic data to match t-SNE expected shape
num_windows, num_samples, time_steps = synthetic_forecasts.shape  # (windows, samples, 20)
synthetic_flat = synthetic_forecasts.reshape(num_windows * num_samples, time_steps, 1)  # (total_samples, 20, 1)

# Extract original sliced data
original_data = np.array([safe_eval(row["BAC"]) for _, row in sliced.iterrows()], dtype=np.float32)  # (num_windows, 20)
original_data = original_data.reshape(original_data.shape[0], time_steps, 1)  #

synthetic_flat = synthetic_flat[:-1]
original_data = original_data[1:]


palette = {"hist": "blue", "gen": "red"}
tsgm.utils.visualize_tsne_unlabeled(
    X_gen=synthetic_flat,
    X=original_data,
    perplexity=10,
    markersize=20,
    alpha=0.5,
    palette=palette
)

plt.savefig("STS_ar_1_100.png", dpi=300, bbox_inches="tight")  # Saves as PNG with high resolution
