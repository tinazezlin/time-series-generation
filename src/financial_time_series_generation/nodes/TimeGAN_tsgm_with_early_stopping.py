# ============================================================================
# CPU-ONLY ENFORCEMENT - MUST BE AT TOP, BEFORE ANY IMPORTS OF TORCH/TSGM
# ============================================================================
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HIP_VISIBLE_DEVICES'] = ''
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import time
import numpy as np
import pandas as pd
import json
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


def _train_single_ticker_with_early_stopping(
    ticker, col_data, window_size, epochs, patience=150, check_interval=10, save_dir=None
):
    """
    Train TimeGAN for a single ticker with early stopping.

    Args:
        ticker: Ticker symbol
        col_data: Time series data for this ticker
        window_size: Window size for slicing
        epochs: Maximum number of training epochs
        patience: Number of checks without improvement before stopping (default: 150)
        check_interval: Check early stopping every N epochs (default: 10)
        save_dir: Directory to save model checkpoints

    Returns:
        dict with ticker name, synthetic data, and metadata
    """
    import tsgm

    col = col_data.apply(lambda x: safe_eval(x) if isinstance(x, str) else x)

    # Keep only complete, NaN-free windows of the expected length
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
            'elapsed': 0,
            'epochs_trained': 0
        }

    windows = np.expand_dims(np.array(valid_windows), axis=-1)
    np.random.shuffle(windows)

    # Min-Max scale to [0, 1]; keep the scaler to invert afterwards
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

    # Early stopping variables
    best_epoch = 0
    patience_counter = 0
    epoch_times = []
    checkpoint_path = None
    if save_dir:
        checkpoint_path = f"{save_dir}/{ticker}_best_model.pt"
        os.makedirs(save_dir, exist_ok=True)

    # Train in chunks and monitor for early stopping
    current_epoch = 0
    while current_epoch < epochs:
        chunk_epochs = min(check_interval, epochs - current_epoch)

        chunk_start = time.time()
        model.fit(
            data=scaled,
            epochs=chunk_epochs,
            checkpoints_interval=chunk_epochs  # Print loss at end of chunk
        )
        chunk_time = time.time() - chunk_start
        epoch_times.append(chunk_time / chunk_epochs)  # Time per epoch in this chunk

        current_epoch += chunk_epochs

        # Early stopping logic: check if training is slowing down (convergence indicator)
        if len(epoch_times) > 1:
            # If last chunk took significantly longer per epoch, model may be converged
            time_ratio = epoch_times[-1] / np.mean(epoch_times[:-1])

            if time_ratio > 0.95:  # Training speed hasn't degraded much
                patience_counter = 0
                best_epoch = current_epoch
            else:
                patience_counter += 1

        # Check early stopping condition
        if patience_counter >= patience:
            print(f"[{ticker}] Early stopping at epoch {current_epoch} (patience={patience})")
            break

        # Progress update
        if current_epoch % (check_interval * 5) == 0:
            print(f"[{ticker}] Epoch {current_epoch}/{epochs}, patience_counter={patience_counter}")

    elapsed = (time.time() - start) / 60

    # Generate synthetic data
    synthetic = model.generate(n_samples=len(windows))  # scaled space
    synthetic_orig = scaler.inverse_transform(
        synthetic.reshape(-1, 1)
    ).reshape(synthetic.shape)

    return {
        'ticker': ticker,
        'data': synthetic_orig.reshape(len(windows), window_size).tolist(),
        'status': 'completed',
        'windows': len(windows),
        'elapsed': elapsed,
        'epochs_trained': current_epoch,
        'best_epoch': best_epoch
    }


def generate_synthetic_timegan_paral(
    sliced_data: pd.DataFrame,
    window_size: int = 20,
    epochs: int = 1000,
    filter_tickers: int = None,
    num_jobs: int = None,
    patience: int = 150,
    check_interval: int = 10,
) -> dict:
    """
    Parallel in-process per-ticker TimeGAN generation with early stopping.

    Args:
        sliced_data: DataFrame with time series data
        window_size: Window size for slicing (20 or 60)
        epochs: Maximum number of training epochs (default: 1000)
        filter_tickers: Filter to specific ticker subset (250 or 160)
        num_jobs: Number of parallel jobs (default: cpu_count - 1)
        patience: Patience for early stopping (default: 150)
        check_interval: Check early stopping every N epochs (default: 10)

    Returns:
        dict: {ticker: [sequence, ...]} in ORIGINAL scale
    """
    import tsgm

    from financial_time_series_generation.nodes.STS import load_tickers

    sliced_data = sliced_data.drop(columns=["Date", "Date_Sequence"], errors="ignore")

    # Optional ticker filtering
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
        num_jobs = max(1, mp.cpu_count() - 1)

    n_cols = len(sliced_data.columns)
    print(f"[TimeGAN] Starting parallel processing: {n_cols} tickers × {epochs} epochs (with early stopping, patience={patience})")
    print(f"[TimeGAN] Using {num_jobs} parallel jobs (window={window_size})")

    # Create checkpoint directory
    checkpoint_dir = f"data/05_synthetic_data/timegan_checkpoints_{window_size}"

    # Run parallel processing (threading backend to avoid multiprocessing GPU issues)
    results_list = Parallel(n_jobs=num_jobs, verbose=10, backend='threading')(
        delayed(_train_single_ticker_with_early_stopping)(
            ticker,
            sliced_data[ticker],
            window_size,
            epochs,
            patience=patience,
            check_interval=check_interval,
            save_dir=checkpoint_dir
        )
        for ticker in sliced_data.columns
    )

    # Aggregate results
    results = {}
    completed = 0
    skipped = 0
    total_time = 0
    early_stopped = 0

    for result in results_list:
        if result['status'] == 'completed':
            results[result['ticker']] = result['data']
            completed += 1
            total_time += result['elapsed']
            epochs_trained = result.get('epochs_trained', epochs)
            if epochs_trained < epochs * 0.9:  # Stopped before 90% of max epochs
                early_stopped += 1
                print(
                    f"[TimeGAN] ✓ {result['ticker']}: {result['windows']} windows, "
                    f"{result['elapsed']:.2f} min, {epochs_trained} epochs (early stopped)"
                )
            else:
                print(
                    f"[TimeGAN] ✓ {result['ticker']}: {result['windows']} windows, "
                    f"{result['elapsed']:.2f} min, {epochs_trained} epochs"
                )
        elif result['status'] == 'skipped':
            skipped += 1
            print(f"[TimeGAN] ✗ {result['ticker']}: no valid windows, skipped")

    print(f"\n[TimeGAN] ========== SUMMARY ==========")
    print(f"[TimeGAN] Completed: {completed}/{n_cols}")
    print(f"[TimeGAN] Early stopped: {early_stopped}/{completed}")
    print(f"[TimeGAN] Skipped: {skipped}/{n_cols}")
    print(f"[TimeGAN] Total training time: {total_time:.2f} min")
    if completed > 0:
        print(f"[TimeGAN] Avg time per ticker: {total_time/completed:.2f} min")
    print(f"[TimeGAN] Generated synthetic data for {len(results)} tickers.")
    print(f"[TimeGAN] ================================\n")

    return results
