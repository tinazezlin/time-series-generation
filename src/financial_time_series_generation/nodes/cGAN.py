import numpy as np
import pandas as pd
from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval
from financial_time_series_generation.nodes.STS import load_tickers
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from joblib import Parallel, delayed
import multiprocessing as mp
import time
import json


def _make_gan_monitor():
    """Lazily builds the GANMonitorNoViz callback class (needs tensorflow)."""
    import tensorflow as tf

    class GANMonitorNoViz(tf.keras.callbacks.Callback):
        def __init__(self, num_samples, latent_dim, labels, save=False, save_path="/tmp"):
            self._num_samples = num_samples
            self._latent_dim = latent_dim
            self._labels = labels
            self._save = save
            self._save_path = save_path

        def on_epoch_end(self, epoch, logs=None):
            random_latent_vectors = tf.random.normal(shape=(self._num_samples, self._latent_dim))
            labels = self._labels[:self._num_samples]
            generator_input = tf.concat([random_latent_vectors, labels], 1)
            generated_samples = self.model.generator(generator_input)

            if self._save:
                np.save(os.path.join(self._save_path, f"epoch_{epoch}_samples.npy"), generated_samples.numpy())

    return GANMonitorNoViz

# =================================== PARALEL =======================================================================================

# Project root, derived from this file's location (src/<pkg>/nodes/cGAN.py -> up 3).
# Avoids hardcoded absolute paths that only existed on the original author's machine.
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

def calculate_rsi(prices, period):
    """
    Calculates the Relative Strength Index (RSI) for a given window of prices.
    
    :param prices: A NumPy array of stock prices.
    :param period: The lookback period for RSI calculation (default: 14).
    :return: The RSI value for the given price window.
    """
    prices = np.array(prices, dtype=np.float32)
    
    if len(prices) < period:
        return np.nan  # Not enough data to compute RSI

    # Compute price differences
    deltas = np.diff(prices)

    # Separate gains and losses
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)

    # Calculate the average gain and loss
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])

    # Avoid division by zero
    if avg_loss == 0:
        return 100.0  # RSI = 100 if no losses
    
    rs = avg_gain / avg_loss  # Relative Strength
    rsi = 100 - (100 / (1 + rs))  # RSI formula

    return rsi


def _train_single_cgan(ticker, col_data, seq_len, save_dir, epochs=700):
    """Train cGAN for a single ticker. Runs in parallel worker."""
    import tsgm
    import tensorflow as tf
    from tensorflow import keras
    GANMonitorNoViz = _make_gan_monitor()

    output_path = f"{save_dir}/{ticker}_synthetic.pkl"

    # Skip if already processed
    if os.path.exists(output_path):
        with open(output_path, "rb") as f:
            return {
                'ticker': ticker,
                'data': pickle.load(f),
                'status': 'cached',
                'elapsed': 0
            }

    start_time = time.time()

    try:
        # Convert string lists to actual lists
        data = col_data.apply(safe_eval)
        array_of_arrays = np.array(data.dropna().tolist(), dtype=object)

        # Convert to numeric format and remove NaNs
        valid_windows = []
        rsi_values = []

        for window in array_of_arrays:
            numeric_window = np.array(window, dtype=np.float32)
            if not np.isnan(numeric_window).any():
                valid_windows.append(numeric_window)
                rsi_values.append(calculate_rsi(numeric_window, seq_len))

        if len(valid_windows) == 0:
            return {
                'ticker': ticker,
                'data': None,
                'status': 'skipped',
                'elapsed': time.time() - start_time
            }

        valid_windows = np.array(valid_windows)
        rsi_values = np.array(rsi_values)

        # Reshape the data
        windows = np.expand_dims(valid_windows, axis=-1)
        rsi_values = rsi_values.reshape((rsi_values.shape[0], 1, 1))

        # Scale the time series data
        scaler = tsgm.utils.TSFeatureWiseScaler((-1, 1))
        X_train = scaler.fit_transform(windows)

        # Scale the RSI values
        rsi_scaler = tsgm.utils.TSFeatureWiseScaler((-1, 1))
        scaled_rsi = rsi_scaler.fit_transform(rsi_values)

        # Ensure compatibility with the model
        scaled_rsi = tf.reshape(scaled_rsi, (scaled_rsi.shape[0], -1))
        scaled_rsi = tf.cast(scaled_rsi, tf.float32)

        # Prepare the cGAN model architecture
        architecture = tsgm.models.architectures.zoo["cgan_base_c4_l1"](
            seq_len=seq_len, feat_dim=1, latent_dim=16, output_dim=1)

        discriminator, generator = architecture.discriminator, architecture.generator

        # Convert data to float32
        X_train = X_train.astype(np.float32)

        # Prepare the dataset for training
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, scaled_rsi))
        train_dataset = train_dataset.shuffle(buffer_size=1024).batch(32)

        # Define the Conditional GAN model
        cond_gan = tsgm.models.cgan.ConditionalGAN(
            discriminator=discriminator, generator=generator, latent_dim=16)

        # Compile the model
        cond_gan.compile(
            d_optimizer=keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5),
            g_optimizer=keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5),
            loss_fn=keras.losses.BinaryCrossentropy(),
        )

        # Train the model
        cbk = GANMonitorNoViz(num_samples=3, latent_dim=16, save=False, labels=scaled_rsi, save_path="/tmp")
        cond_gan.fit(train_dataset, epochs=epochs, callbacks=[cbk], verbose=0)

        # Generate synthetic data
        X_gen = cond_gan.generate(scaled_rsi)
        X_gen = X_gen.numpy()

        # Inverse transform to get data back to original scale
        synthetic_data_original_scale = scaler.inverse_transform(X_gen.reshape(-1, 1)).reshape(X_gen.shape)

        # Save the synthetic data
        with open(output_path, "wb") as f:
            pickle.dump(synthetic_data_original_scale, f)

        elapsed = time.time() - start_time

        return {
            'ticker': ticker,
            'data': synthetic_data_original_scale,
            'status': 'completed',
            'elapsed': elapsed
        }

    except Exception as e:
        return {
            'ticker': ticker,
            'data': None,
            'status': 'error',
            'error': str(e),
            'elapsed': time.time() - start_time
        }


def train_cgan_for_column(column, data, seq_len, save_dir, synthetic_results, ticker_runtime_log):
    """Legacy wrapper - kept for compatibility"""
    result = _train_single_cgan(column, data, seq_len, save_dir)
    if result['status'] in ['completed', 'cached']:
        synthetic_results[column] = result['data']
    ticker_runtime_log[column] = result['elapsed']
    return column, result.get('data')


def generate_synthetic_cgan_cols(sliced_data: pd.DataFrame, window_size: int, epochs: int = 700, num_jobs: int = None) -> dict:
    """
    Parallel cGAN training for each column in sliced_data.

    Args:
        sliced_data (pd.DataFrame): DataFrame containing time series slices.
        window_size (int): The slicing window size (e.g., 20, 60).
        epochs (int): Number of training epochs per ticker (default: 700).
        num_jobs (int): Number of parallel jobs (default: auto-detect).

    Returns:
        dict: Dictionary where keys are ticker names, and values are synthetic sequences.
    """

    # Create separate folder for each window size
    experiment_name = f"cgan_experiment_{window_size}_160"
    save_dir = f"{project_path}/data/05_synthetic_data/{experiment_name}"
    os.makedirs(save_dir, exist_ok=True)

    # Auto-detect available cores if not specified
    if num_jobs is None:
        num_jobs = max(1, mp.cpu_count() - 1)

    n_tickers = len(sliced_data.columns)
    print(f"[cGAN] Starting parallel processing: {n_tickers} tickers × {epochs} epochs")
    print(f"[cGAN] Using {num_jobs} parallel jobs (window={window_size})")

    # Run parallel processing
    results_list = Parallel(n_jobs=num_jobs, verbose=10)(
        delayed(_train_single_cgan)(
            ticker,
            sliced_data[ticker],
            window_size,
            save_dir,
            epochs
        )
        for ticker in sliced_data.columns
    )

    # Aggregate results
    synthetic_results = {}
    ticker_runtime_log = {}
    completed = 0
    skipped = 0
    total_time = 0

    for result in results_list:
        ticker = result['ticker']
        elapsed = result['elapsed']
        ticker_runtime_log[ticker] = elapsed

        if result['status'] == 'completed':
            synthetic_results[ticker] = result['data']
            completed += 1
            total_time += elapsed
            print(f"[cGAN] ✓ {ticker}: {elapsed:.2f} min")
        elif result['status'] == 'cached':
            synthetic_results[ticker] = result['data']
            completed += 1
        elif result['status'] == 'skipped':
            skipped += 1
            print(f"[cGAN] ✗ {ticker}: no valid windows, skipped")
        elif result['status'] == 'error':
            print(f"[cGAN] ✗ {ticker}: error - {result.get('error', 'unknown')}")

    # Save the final combined dictionary
    final_output_path = f"{project_path}/data/05_synthetic_data/cgan_synthetic_paral_{window_size}_160.pkl"
    if len(synthetic_results) > 0:
        print(f"\n[cGAN] Saving final synthetic dataset with {len(synthetic_results)} keys.")
        with open(final_output_path, "wb") as f:
            pickle.dump(synthetic_results, f)
    else:
        print("[cGAN] No synthetic data to save!")

    ticker_runtime_path = f"{project_path}/data/05_synthetic_data/runtime/cgan_ticker_runtime_log_{window_size}.json"
    os.makedirs(os.path.dirname(ticker_runtime_path), exist_ok=True)
    with open(ticker_runtime_path, "w") as f:
        json.dump(ticker_runtime_log, f, indent=4)

    print(f"\n[cGAN] ========== SUMMARY ==========")
    print(f"[cGAN] Completed: {completed}/{n_tickers}")
    print(f"[cGAN] Skipped: {skipped}/{n_tickers}")
    print(f"[cGAN] Total training time: {total_time:.2f} min")
    if completed > 0:
        print(f"[cGAN] Avg time per ticker: {total_time/completed:.2f} min")
    print(f"[cGAN] ================================\n")

    return synthetic_results

def load_sliced_data(window_size):
    """Load sliced_data_{window_size} from Kedro's data directory."""
    file_path = f"{project_path}/data/03_sliced_data/sliced_data_{window_size}.pkl"
    if os.path.exists(file_path):
        return pd.read_pickle(file_path)
    else:
        raise FileNotFoundError(f"{file_path} not found! Ensure sliced_data_{window_size} is properly saved via data_preprocessing_only pipeline.")



def run_cgan(window_size, epochs: int = 700, num_jobs: int = None):
    """Run cGAN training and measure the execution time."""
    print("Running cGAN")  # Debug print

    start_time = time.time()  # Start the timer

    sliced_data = load_sliced_data(window_size)

    # ===================JUST FOR TIME EXECUTION MEASURING=================================
    tickers_file = "data/05_synthetic_data/tickers_160.txt"  # Change to tickers.json if needed
    saved_tickers = load_tickers(tickers_file)

    # Filter sliced data to only include saved tickers
    filtered_columns = [col for col in sliced_data.columns if col in saved_tickers]
    sliced_data = sliced_data[filtered_columns]
    # =====================================================================================

    generate_synthetic_cgan_cols(sliced_data, window_size, epochs=epochs, num_jobs=num_jobs)

    end_time = time.time()  # End the timer
    elapsed_time = end_time - start_time  # Compute elapsed time in seconds

    # Save execution time to a JSON log file
    log_file_path = f"{project_path}/data/05_synthetic_data/runtime/cgan_runtime_log_160.json"
    
    # Create a dictionary to store execution times
    runtime_data = {}
    if os.path.exists(log_file_path):
        with open(log_file_path, "r") as f:
            runtime_data = json.load(f)  # Load existing log if it exists

    # Store runtime for the current execution
    runtime_data[f"window_size_{window_size}"] = elapsed_time

    with open(log_file_path, "w") as f:
        json.dump(runtime_data, f, indent=4)  # Save to JSON file

    print(f"cGAN execution for window size {window_size} took {elapsed_time:.2f} seconds.")

    # Now load the generated synthetic data
    synthetic_data_path = f"{project_path}/data/05_synthetic_data/cgan_synthetic_paral_{window_size}.pkl"
    
    if os.path.exists(synthetic_data_path):
        with open(synthetic_data_path, "rb") as f:
            synthetic_data = pickle.load(f)
        return synthetic_data  # Return the synthetic data
    else:
        raise FileNotFoundError(f"Synthetic data file not found at {synthetic_data_path}")
    

def create_final_dict_from_experiments(experiments_folder, save_folder):
    final_dict = {}

    # List all files in the cgan_experiments folder
    for filename in os.listdir(experiments_folder):
        file_path = os.path.join(experiments_folder, filename)

        # Check if the file is a pickle file
        if os.path.isfile(file_path) and filename.endswith(".pkl"):
            try:
                with open(file_path, "rb") as file:
                    # Load the experiment result (assuming the file contains a dictionary or a DataFrame)
                    experiment_result = pickle.load(file)
                    stock_ticker = filename.split('_')[0]  # Extract stock ticker (before the '_synthetic.pkl')
                    final_dict[stock_ticker] = experiment_result
                    print(f"Loaded synthetic data for {stock_ticker}")
            except Exception as e:
                print(f"Error loading file {filename}: {e}")
        else:
            print(f"Skipping {filename}, not a valid file.")
    # Save tickers list to a text file and a JSON file in the chosen folder
    tickers_list = list(final_dict.keys())

    # Ensure the save folder exists
    os.makedirs(save_folder, exist_ok=True)

    # Save as a text file (one ticker per line)
    tickers_txt_path = os.path.join(save_folder, "tickers.txt")
    with open(tickers_txt_path, "w") as txt_file:
        for ticker in tickers_list:
            txt_file.write(f"{ticker}\n")

    # Save as a JSON file
    tickers_json_path = os.path.join(save_folder, "tickers.json")
    with open(tickers_json_path, "w") as json_file:
        json.dump(tickers_list, json_file, indent=4)

    print(f"Tickers saved in {tickers_txt_path} and {tickers_json_path}")

    return final_dict




