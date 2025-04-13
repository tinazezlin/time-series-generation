import numpy as np
import tsgm
import tensorflow as tf
from tensorflow import keras
import pandas as pd
from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import time
import json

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




def generate_synthetic_cgan(sliced_data: pd.DataFrame, latent_dim=8, output_dim=2, feature_dim=1, batch_size=32, seq_len=20) -> np.ndarray:
    """
    Generate synthetic time series using cGAN from sliced_data.
    
    Args:
        sliced_data (pd.DataFrame): The input data containing the sliced time series.
        latent_dim (int): The dimension of the latent space for the generator.
        output_dim (int): The output dimension (e.g., 2 for bidirectional).
        feature_dim (int): The feature dimension for the time series.
        batch_size (int): Batch size for training.
        seq_len (int): Sequence length of time series.
        
    Returns:
        np.ndarray: Generated synthetic time series data.
    """
    
    # Prepare the training data
    sliced_data = sliced_data.drop(columns=['Date', 'Date_Sequence'])

    # Apply the safe_eval function to all columns
    for column in sliced_data.columns:
        # Only apply it to columns that contain strings (skip numeric columns)
        sliced_data[column] = sliced_data[column].apply(lambda x: safe_eval(x) if isinstance(x, str) else x)
    
    # Ensure data is in expected format
    array_of_arrays = np.array(sliced_data.values.flatten().tolist())
    windows = np.expand_dims(array_of_arrays, axis=-1)

    # Remove windows containing NaN values
    valid_windows = []
    for window in array_of_arrays:
        if not np.any(np.isnan(window)):  # Check if any NaN is present in the window
            valid_windows.append(window)

    # Convert the valid windows back to a numpy array and reshape
    valid_windows = np.array(valid_windows)
    windows = np.expand_dims(valid_windows, axis=-1)
    
    # Preprocess the data
    scaler = tsgm.utils.TSFeatureWiseScaler((-1, 1))
    X_train = scaler.fit_transform(windows)
    train_labels = np.array([1 if window[-1] > window[-2] else 0 for window in windows])  # Label: 1 if increasing, 0 if decreasing
    
    # Prepare the cGAN model architecture
    architecture = tsgm.models.architectures.zoo["cgan_base_c4_l1"](
        seq_len=seq_len, feat_dim=feature_dim, latent_dim=latent_dim, output_dim=output_dim)
    
    discriminator, generator = architecture.discriminator, architecture.generator
    train_labels = keras.utils.to_categorical(train_labels, 2)  # One-hot encode the labels
    
    X_train = X_train.astype(np.float32)
    train_labels = train_labels.astype(np.float32)
    
    # Prepare the dataset for training
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, train_labels))
    train_dataset = train_dataset.shuffle(buffer_size=1024).batch(batch_size)
    
    # Define the Conditional GAN model
    cond_gan = tsgm.models.cgan.ConditionalGAN(
        discriminator=discriminator, generator=generator, latent_dim=latent_dim)
    
    # Compile the model
    cond_gan.compile(
        d_optimizer=keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5),
        g_optimizer=keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5),
        loss_fn=keras.losses.BinaryCrossentropy(),
    )
    
    # Train the model
    cbk = GANMonitorNoViz(num_samples=3, latent_dim=latent_dim, save=False, labels=train_labels, save_path="/tmp")
    cond_gan.fit(train_dataset, epochs=1000, callbacks=[cbk])
    
    # Generate synthetic data
    X_gen = cond_gan.generate(train_labels)
    X_gen = X_gen.numpy()
    
    # Inverse transform to get data back to original scale
    synthetic_data_original_scale = scaler.inverse_transform(X_gen.reshape(-1, 1)).reshape(X_gen.shape)
    
    np.save("data/05_synthetic_data/cgan_synthetic_data_20.npy", synthetic_data_original_scale)

# =================================== PARALEL =======================================================================================

project_path = "/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation"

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


def train_cgan_for_column(column, data, seq_len, save_dir,synthetic_results):
    """Trains cGAN on a specific column and saves synthetic data."""
    
    output_path = f"{save_dir}/{column}_synthetic.pkl"

    # Skip training if the column was already processed
    if os.path.exists(output_path):
        print(f"Skipping {column}, already processed.")
        with open(output_path, "rb") as f:
            #return column, pickle.load(f)
            synthetic_data = pickle.load(f)
            synthetic_results[column] = synthetic_data
            return column, synthetic_data

    print(f"Training cGAN for column: {column} (Window: {seq_len})")

    # Convert string lists to actual lists if needed
    data = data.apply(safe_eval)
    array_of_arrays = np.array(data.dropna().tolist(), dtype=object)

    # Convert to numeric format and remove NaNs
    valid_windows = []
    rsi_values = []

    for window in array_of_arrays:
        numeric_window = np.array(window, dtype=np.float32)  # Ensure conversion to floats
        if not np.isnan(numeric_window).any():  # Check for NaNs safely
            valid_windows.append(numeric_window)
            rsi_values.append(calculate_rsi(numeric_window, seq_len))  # Compute RSI

    valid_windows = np.array(valid_windows)
    rsi_values = np.array(rsi_values)  

    # Reshape the data
    windows = np.expand_dims(valid_windows, axis=-1)  # Adding channel dimension for time series
    rsi_values = rsi_values.reshape((rsi_values.shape[0], 1, 1))  # Reshaping for consistency

    # Scale the time series data
    scaler = tsgm.utils.TSFeatureWiseScaler((-1, 1))  # Scaling to range [-1, 1]
    X_train = scaler.fit_transform(windows)

    # Scale the RSI values
    rsi_scaler = tsgm.utils.TSFeatureWiseScaler((-1, 1))
    scaled_rsi = rsi_scaler.fit_transform(rsi_values)

    # Ensure compatibility with the model (reshape if needed)
    scaled_rsi = tf.reshape(scaled_rsi, (scaled_rsi.shape[0], -1))
    scaled_rsi = tf.cast(scaled_rsi, tf.float32)

    # Prepare the cGAN model architecture
    architecture = tsgm.models.architectures.zoo["cgan_base_c4_l1"](
        seq_len=seq_len, feat_dim=1, latent_dim=16, output_dim=1)  # Output_dim = 1 (no need for classification)

    discriminator, generator = architecture.discriminator, architecture.generator

    # Convert data to float32
    X_train = X_train.astype(np.float32)

    # Prepare the dataset for training (inputs now include RSI)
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
    cond_gan.fit(train_dataset, epochs=700, callbacks=[cbk])

    # Generate synthetic data
    X_gen = cond_gan.generate(scaled_rsi)
    X_gen = X_gen.numpy()

    # Inverse transform to get data back to original scale
    synthetic_data_original_scale = scaler.inverse_transform(X_gen.reshape(-1, 1)).reshape(X_gen.shape)

    # Add synthetic data for this column to the results dictionary
    synthetic_results[column] = synthetic_data_original_scale

    # Save the synthetic data for this column
    with open(output_path, "wb") as f:
        pickle.dump(synthetic_data_original_scale, f)

    return column, synthetic_data_original_scale


def generate_synthetic_cgan_cols(sliced_data: pd.DataFrame, window_size: int) -> dict:
    """
    Train cGAN separately for each column in sliced_data and generate synthetic time series.
    
    - Saves results per column inside `05_synthetic_data/cgan_experiment_{window_size}`
    - Saves the final combined dictionary in `05_synthetic_data/`

    Args:
        sliced_data (pd.DataFrame): DataFrame containing time series slices.
        window_size (int): The slicing window size (e.g., 20, 60).

    Returns:
        dict: Dictionary where keys are ticker names, and values are lists of synthetic sequences.
    """
    
    # Create separate folder for each window size
    experiment_name = f"cgan_experiment_{window_size}"
    save_dir = f"{project_path}/data/05_synthetic_data/{experiment_name}"
    os.makedirs(save_dir, exist_ok=True)

    # Drop unnecessary columns
    sliced_data = sliced_data.drop(columns=['Date', 'Date_Sequence'], errors='ignore')

    synthetic_results = {}

    # Parallel execution for each column
    with ThreadPoolExecutor() as executor:
        futures = {executor.submit(train_cgan_for_column, col, sliced_data[col], window_size, save_dir, synthetic_results): col 
                   for col in sliced_data.columns}

        for future in futures:
            col = futures[future]  # Get column name
            try:
                col, synthetic_data = future.result()
               # if synthetic_data is not None:
               #     synthetic_results[col] = synthetic_data
            except Exception as e:
                print(f"Error processing column {col}: {e}")
                continue  # Skip this column and move to the next one
            
    # Save the final combined dictionary in `05_synthetic_data/`
    final_output_path = f"{project_path}/data/05_synthetic_data/cgan_synthetic_paral_{window_size}.pkl"
    """ with open(final_output_path, "wb") as f:
        pickle.dump(synthetic_results, f)

    print(f"Final synthetic dataset saved: {final_output_path}") """
    if len(synthetic_results) > 0:
        print(f"Saving final synthetic dataset with {len(synthetic_results)} keys.")
        with open(final_output_path, "wb") as f:
            pickle.dump(synthetic_results, f)
    else:
        print("No synthetic data to save!")
        
    return synthetic_results

def load_sliced_data(window_size):
    """Load sliced_data_{window_size} from the saved pickle file."""
    file_path = f"{project_path}/sliced_data_{window_size}.pkl"
    if os.path.exists(file_path):
        return pd.read_pickle(file_path)
    else:
        raise FileNotFoundError(f"{file_path} not found! Ensure sliced_data_{window_size} is properly saved.")



def run_cgan(window_size):
    """Run cGAN training and measure the execution time."""
    print("Running cGAN")  # Debug print

    start_time = time.time()  # Start the timer

    sliced_data = load_sliced_data(window_size)
    generate_synthetic_cgan_cols(sliced_data, window_size)

    end_time = time.time()  # End the timer
    elapsed_time = end_time - start_time  # Compute elapsed time in seconds

    # Save execution time to a JSON log file
    log_file_path = f"/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation/data/05_synthetic_data/cgan_runtime_log.json"
    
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
    synthetic_data_path = f"/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation/data/05_synthetic_data/cgan_synthetic_paral_{window_size}.pkl"
    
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




