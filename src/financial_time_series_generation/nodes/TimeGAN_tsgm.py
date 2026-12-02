# GPU is enabled (confirmed working on this server's AMD RX 9070 XT / ROCm 6.4
# PyTorch build -- see validate_timegan_gpu.py). The CPU-only enforcement that
# used to live here (CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='') was a
# workaround for a since-fixed wheel/driver mismatch; it silently blocked GPU
# use from inside this module regardless of the shell environment, which is
# why cleaning ~/.bashrc alone didn't fix GPU detection. Do not re-add these
# without a reason -- if you need to force CPU again temporarily, set
# TIMEGAN_FORCE_CPU=1 in the environment before running instead of hardcoding
# it here.
import os
if os.environ.get("TIMEGAN_FORCE_CPU") == "1":
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HIP_VISIBLE_DEVICES'] = ''

import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from joblib import Parallel, delayed
import multiprocessing as mp

# Monkey-patch numpy.round to handle PyTorch tensors with gradients
_original_round = np.round
def _patched_round(a, decimals=0, out=None):
    """Handle PyTorch tensors that require gradients."""
    try:
        import torch
        if isinstance(a, torch.Tensor):
            a = a.detach().cpu().numpy()
    except:
        pass
    return _original_round(a, decimals=decimals, out=out)

np.round = _patched_round

# Function to safely evaluate the string, with NaN handling
def safe_eval(x):
    try:
        return eval(x, {"nan": np.nan})
    except Exception as e:
        print(f"Error evaluating: {x}, {e}")
        return x  # Return the original value if there's an error


def _train_single_ticker(ticker, col_data, window_size, epochs):
    """
    Train TimeGAN for a single ticker. Runs in parallel worker.

    Args:
        ticker: Ticker symbol
        col_data: Time series data for this ticker
        window_size: Window size for slicing
        epochs: Number of training epochs

    Returns:
        dict with ticker name, synthetic data, and metadata
    """
    import tsgm

    col = col_data.apply(lambda x: safe_eval(x) if isinstance(x, str) else x)

    # Keep only complete, NaN-free windows of the expected length.
    valid_windows = []
    for w in col.dropna().tolist():
        arr = np.array(w, dtype=np.float32)
        if arr.ndim == 1 and arr.shape[0] == window_size and not np.isnan(arr).any():
            valid_windows.append(arr)

    if len(valid_windows) == 0:
        return {
            'ticker': ticker,
            'data': None,
            'status': 'skipped',
            'windows': 0,
            'elapsed': 0
        }

    windows = np.expand_dims(np.array(valid_windows), axis=-1)  # (N, window_size, 1)
    np.random.shuffle(windows)

    # Min-Max scale to [0, 1]; keep the scaler to invert afterwards.
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(windows.reshape(-1, 1)).reshape(windows.shape)

    model = tsgm.models.timeGAN.TimeGAN(
        seq_len=window_size,
        module="gru",
        hidden_dim=24,
        n_features=1,
        n_layers=3,
        batch_size=128,
        gamma=1.0,
    )
    model.compile()

    start = time.time()
    model.fit(data=scaled, epochs=epochs)
    elapsed = (time.time() - start) / 60

    synthetic = model.generate(n_samples=len(windows))  # scaled space
    synthetic_orig = scaler.inverse_transform(
        synthetic.reshape(-1, 1)
    ).reshape(synthetic.shape)

    return {
        'ticker': ticker,
        'data': synthetic_orig.reshape(len(windows), window_size).tolist(),
        'status': 'completed',
        'windows': len(windows),
        'elapsed': elapsed
    }


def generate_synthetic_timegan_paral(
    sliced_data: pd.DataFrame,
    window_size: int = 20,
    epochs: int = 1000,
    filter_tickers: int = None,
    num_jobs: int = None,
) -> dict:
    """
    Parallel in-process per-ticker TimeGAN generation using tsgm.

    Mirrors the experimental setup: each time series (ticker) is trained
    independently; windows containing NaNs are dropped; data is Min-Max scaled
    and shuffled; TimeGAN uses hidden_dim=24, 3 GRU layers, batch_size=128,
    trained for `epochs` (default 1000); generated sequences are inverse-
    transformed back to the original scale.

    Args:
        sliced_data: DataFrame with time series data
        window_size: Window size for slicing (20 or 60)
        epochs: Number of training epochs per ticker
        filter_tickers: Filter to specific ticker subset (250 or 160)
        num_jobs: Number of parallel jobs (default: cpu_count - 1)

    Returns:
        dict: {ticker: [sequence, ...]} in ORIGINAL scale
    """
    import tsgm  # heavy import kept lazy

    # Local import to avoid a hard module-level dependency cycle.
    from financial_time_series_generation.nodes.STS import load_tickers

    sliced_data = sliced_data.drop(columns=["Date", "Date_Sequence"], errors="ignore")

    # Optional ticker filtering (matches the legacy 250/160 subset behavior).
    if filter_tickers:
        tickers_file = (
            "data/05_synthetic_data/tickers.txt"
            if filter_tickers == 250
            else "data/05_synthetic_data/tickers_160.txt"
        )
        saved_tickers = load_tickers(tickers_file)
        cols = [c for c in sliced_data.columns if c in saved_tickers]
        sliced_data = sliced_data[cols]
        print(f"[TimeGAN] Filtered to {len(cols)} tickers via {tickers_file}")

    # Auto-detect available cores if not specified
    if num_jobs is None:
        num_jobs = max(1, mp.cpu_count() - 1)  # Leave 1 core free

    n_cols = len(sliced_data.columns)
    print(f"[TimeGAN] Starting parallel processing: {n_cols} tickers × {epochs} epochs")
    print(f"[TimeGAN] Using {num_jobs} parallel jobs (window={window_size})")

    # Run parallel processing (threading backend to avoid multiprocessing GPU issues)
    results_list = Parallel(n_jobs=num_jobs, verbose=10, backend='threading')(
        delayed(_train_single_ticker)(
            ticker,
            sliced_data[ticker],
            window_size,
            epochs
        )
        for ticker in sliced_data.columns
    )

    # Aggregate results
    results = {}
    completed = 0
    skipped = 0
    total_time = 0

    for result in results_list:
        if result['status'] == 'completed':
            results[result['ticker']] = result['data']
            completed += 1
            total_time += result['elapsed']
            print(
                f"[TimeGAN] ✓ {result['ticker']}: {result['windows']} windows, "
                f"{result['elapsed']:.2f} min"
            )
        elif result['status'] == 'skipped':
            skipped += 1
            print(f"[TimeGAN] ✗ {result['ticker']}: no valid windows, skipped")

    print(f"\n[TimeGAN] ========== SUMMARY ==========")
    print(f"[TimeGAN] Completed: {completed}/{n_cols}")
    print(f"[TimeGAN] Skipped: {skipped}/{n_cols}")
    print(f"[TimeGAN] Total training time: {total_time:.2f} min")
    if completed > 0:
        print(f"[TimeGAN] Avg time per ticker: {total_time/completed:.2f} min")
    print(f"[TimeGAN] Generated synthetic data for {len(results)} tickers.")
    print(f"[TimeGAN] ================================\n")

    return results


def generate_synthetic_timegan(sliced_data: pd.DataFrame) -> np.ndarray:
    """
    Generate synthetic time series using TimeGAN from sliced_data.
    """
    import tsgm
    sliced_data = sliced_data.drop(columns=['Date', 'Date_Sequence'])


    # Apply the safe_eval function to all columns
    for column in sliced_data.columns:
        # Only apply it to columns that contain strings (skip numeric columns)
        sliced_data[column] = sliced_data[column].apply(lambda x: safe_eval(x) if isinstance(x, str) else x)
    
    # Ensure data is in expected format
    array_of_arrays = np.array(sliced_data.values.flatten().tolist())

    # Remove windows containing NaN values
    valid_windows = []
    for window in array_of_arrays:
        if not np.any(np.isnan(window)):  # Check if any NaN is present in the window
            valid_windows.append(window)

    # Convert the valid windows back to a numpy array and reshape
    valid_windows = np.array(valid_windows)
    windows = np.expand_dims(valid_windows, axis=-1)
    
    """ scaler = tsgm.utils.TSFeatureWiseScaler()
    scaled_windows = scaler.fit_transform(windows) """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_windows = scaler.fit_transform(windows.reshape(-1, 1)).reshape(windows.shape)
    
    # Define TimeGAN model
    seq_len = scaled_windows.shape[1]  # Assume time dimension from data
    model = tsgm.models.timeGAN.TimeGAN(
        seq_len=seq_len,
        module="gru",
        hidden_dim=24,
        n_features=1,  # Assuming one feature per time series
        n_layers=3,
        batch_size=128,
        gamma=1.0,
    )
    
    model.compile()
    
    # Train model
    start = time.time()
    #model.fit(data=scaled_windows, epochs=10000)
    model.fit(data=scaled_windows, epochs=5000, early_stopping=True)
    end = time.time()
    print("Elapsed time:", (end - start) / 60, "min")
    
    # Generate synthetic data
    synthetic_data = model.generate(n_samples=len(windows))
    #synthetic_data_original_scale = scaler.inverse_transform(synthetic_data.reshape(-1, 1)).reshape(synthetic_data.shape)
    synthetic_data_original_scale = scaler.inverse_transform(synthetic_data.reshape(-1, 1)).reshape(synthetic_data.shape)

    
    # Save synthetic data directly as .npy file
    np.save("data/05_synthetic_data/timegan_synthetic_data_20_new.npy", synthetic_data_original_scale)


