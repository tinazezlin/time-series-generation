import numpy as np
import pandas as pd
from tslearn.metrics import dtw
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
import ast
import matplotlib.pyplot as plt
from typing import Optional
import seaborn as sns
import os
from financial_time_series_generation.nodes.ts2g2 import plot_original_vs_synthetic
import re
import ruptures as rpt
from sklearn.linear_model import LinearRegression

#from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval

def safe_eval(x):
    try:
        return ast.literal_eval(x)
    except:
        return x

def evaluate_reconstruction_metrics(sliced_data: pd.DataFrame, synthetic_data: dict) -> pd.DataFrame:
    """
    Compare original and synthetic time series slices and return quality metrics.
    """
    sliced_data = sliced_data.drop(columns=["Date", "Date_Sequence"], errors="ignore")

    results = []
    total_tickers = len(sliced_data.columns)

    for idx, ticker in enumerate(sliced_data.columns, 1):

        # Convert stringified lists to actual lists if needed
        column_data = sliced_data[ticker].apply(lambda x: safe_eval(x) if isinstance(x, str) else x)
        
        # Remove NaN-containing slices
        orig_slices = [
            np.array(s) for s in column_data 
            if isinstance(s, (list, np.ndarray)) and not np.any(pd.isna(s))
        ]

        if ticker not in synthetic_data:
            continue
        
        synth_slices = synthetic_data[ticker]

        for i, (orig, synth) in enumerate(zip(orig_slices, synth_slices)):
            orig = np.array(orig)
            synth = np.array(synth)

            # Flatten if 2D with single row to 1D
            if orig.ndim == 2 and orig.shape[0] == 1:
                orig = orig.flatten()
            if synth.ndim == 2 and synth.shape[0] == 1:
                synth = synth.flatten()

            if len(orig) == 0 or len(synth) == 0:
                continue

            # Ensure same length
            min_len = min(len(orig), len(synth))
            orig = orig[:min_len]
            synth = synth[:min_len]

            try:
                dtw_distance = dtw(orig, synth)
            except Exception as e:
                print(f"[ERROR] DTW failed for ticker {ticker} slice {i}: {e}")
                dtw_distance = np.nan

            try:
                mae = mean_absolute_error(orig, synth)
            except Exception as e:
                print(f"[ERROR] MAE failed for ticker {ticker} slice {i}: {e}")
                mae = np.nan

            try:
                mse = mean_squared_error(orig, synth)
            except Exception as e:
                print(f"[ERROR] MSE failed for ticker {ticker} slice {i}: {e}")
                mse = np.nan

            try:
                corr, _ = pearsonr(orig, synth)
            except Exception as e:
                print(f"[ERROR] Pearson correlation failed for ticker {ticker} slice {i}: {e}")
                corr = np.nan

            results.append({
                "ticker": ticker,
                "slice_index": i,
                "dtw": dtw_distance,
                "mae": mae,
                "mse": mse,
                "correlation": corr,
            })

    print(f"Completed processing all tickers.")
    return pd.DataFrame(results)



def analyze_reconstruction_metrics(
    metrics_df: pd.DataFrame, 
    top_n: int = 10, 
    plot: bool = False
) -> dict:
    """
    Analyze reconstruction metrics for synthetic time series.

    Args:
        metrics_df: DataFrame with columns ['ticker', 'slice_index', 'dtw', 'mae', 'mse', 'correlation']
        top_n: Number of worst-performing tickers to highlight
        plot: Whether to generate plots (useful for local analysis, can be False in pipeline runs)

    Returns:
        dict with keys:
          - summary_df: aggregated statistics per ticker
          - worst_dtw: top_n tickers with highest mean DTW
          - worst_mae: top_n tickers with highest mean MAE
          - worst_mse: top_n tickers with highest mean MSE
          - worst_corr: top_n tickers with lowest mean correlation
    """
    # Aggregate metrics by ticker
    summary_df = metrics_df.groupby('ticker').agg(
        dtw_mean=('dtw', 'mean'),
        dtw_median=('dtw', 'median'),
        dtw_std=('dtw', 'std'),
        mae_mean=('mae', 'mean'),
        mae_median=('mae', 'median'),
        mae_std=('mae', 'std'),
        mse_mean=('mse', 'mean'),
        mse_median=('mse', 'median'),
        mse_std=('mse', 'std'),
        corr_mean=('correlation', 'mean'),
        corr_median=('correlation', 'median'),
        corr_std=('correlation', 'std')
    ).reset_index()

    if plot:
        metrics = ['dtw', 'mae', 'mse', 'correlation']
        plt.figure(figsize=(16, 10))
        for i, metric in enumerate(metrics, 1):
            plt.subplot(2, 2, i)
            sns.boxplot(data=metrics_df, x=metric)
            plt.title(f'Distribution of {metric.upper()} across all slices')
            plt.grid(True)
        plt.tight_layout()
        plt.show()

    worst_dtw = summary_df.sort_values('dtw_mean', ascending=False).head(top_n)
    worst_mae = summary_df.sort_values('mae_mean', ascending=False).head(top_n)
    worst_mse = summary_df.sort_values('mse_mean', ascending=False).head(top_n)
    worst_corr = summary_df.sort_values('corr_mean').head(top_n)
    
    filtered_df = summary_df[
        (summary_df['dtw_mean'] > 0) &
        (summary_df['mae_mean'] > 0) &
        (summary_df['mse_mean'] > 0)
    ]
    
    best_dtw = filtered_df.sort_values('dtw_mean', ascending=True).head(top_n)
    best_mae = filtered_df.sort_values('mae_mean', ascending=True).head(top_n)
    best_mse = filtered_df.sort_values('mse_mean', ascending=True).head(top_n)
    best_corr = filtered_df.sort_values('corr_mean', ascending=False).head(top_n)


    # Optional info prints - can replace with logger if needed
    print(f"\n[INFO] Top {top_n} worst-performing tickers based on mean metrics:")
    print("\nWorst by DTW distance:")
    print(worst_dtw[['ticker', 'dtw_mean']])
    print("\nWorst by MAE:")
    print(worst_mae[['ticker', 'mae_mean']])
    print("\nWorst by MSE:")
    print(worst_mse[['ticker', 'mse_mean']])
    print("\nWorst by Correlation (lowest):")
    print(worst_corr[['ticker', 'corr_mean']])

    return {
        "summary_df": summary_df,
        "worst_dtw": worst_dtw,
        "worst_mae": worst_mae,
        "worst_mse": worst_mse,
        "worst_corr": worst_corr,
        "best_dtw": best_dtw,
        "best_mae": best_mae,
        "best_mse": best_mse,
        "best_corr": best_corr
    }

def is_valid_list_series(series: pd.Series) -> bool:
    """Checks if any list in the series contains valid numeric values."""
    try:
        flattened = [v for sublist in series.dropna() 
                     if isinstance(sublist, list) 
                     for v in sublist if v is not None and not pd.isna(v)]
        return len(flattened) > 0
    except Exception:
        return False

def safe_literal_eval(s):
    # Replace 'nan' with 'None' for safe literal_eval parsing
    s_clean = re.sub(r'\bnan\b', 'None', s, flags=re.IGNORECASE)
    return ast.literal_eval(s_clean)

def flatten_and_clean(lst):
    """
    Flatten nested lists/arrays recursively and remove NaNs.
    Returns a flat list of numeric values.
    """
    flat_list = []
    for v in lst:
        if isinstance(v, (list, tuple, np.ndarray)):
            flat_list.extend(flatten_and_clean(v))
        else:
            if not pd.isna(v):
                flat_list.append(v)
    return flat_list

def plot_orig_vs_synt(ticker, sliced_data, synthetic_data, output_path):
    try:
        print(f"[DEBUG] Ticker: {ticker}")
        print(f"[DEBUG] Type of sliced_data: {type(sliced_data)}")
        print(f"[DEBUG] Type of synthetic_data[{ticker}]: {type(synthetic_data[ticker])}")

        # --- Parse original data ---
        if ticker not in sliced_data.columns:
            raise ValueError(f"Ticker {ticker} not found in sliced_data")

        orig_data = sliced_data[ticker].apply(
            lambda x: flatten_and_clean(
                safe_literal_eval(x) if isinstance(x, str) else x
            )
        )
        orig_data = np.concatenate(orig_data.tolist())

        # --- Parse synthetic data ---
        synth_raw = synthetic_data[ticker]
        if isinstance(synth_raw, list):
            synth_data = flatten_and_clean(synth_raw)
            synth_data = np.array(synth_data)
        else:
            raise TypeError(f"Synthetic data for {ticker} must be a list")

        # --- Handle dates ---
        if "Date_Sequence" not in sliced_data.columns:
            raise ValueError("Date_Sequence column missing in sliced_data")

        date_seq = sliced_data["Date_Sequence"].apply(
            lambda x: safe_literal_eval(x) if isinstance(x, str) else x
        )
        date_sequences = np.concatenate(date_seq.tolist())
        dates = pd.to_datetime(date_sequences)

        # --- Plot ---
        plt.figure(figsize=(15, 5))
        plt.plot(dates[:len(orig_data)], orig_data, label="Original", color="blue")
        plt.plot(dates[:len(synth_data)], synth_data, label="Synthetic", color="orange")
        plt.title(f"{ticker}: Original vs Synthetic")
        plt.xlabel("Date")
        plt.ylabel("Value")
        plt.legend()
        plt.tight_layout()
        os.makedirs(output_path, exist_ok=True)
        plt.savefig(os.path.join(output_path, f"{ticker}_comparison.png"))
        plt.close()

        print(f"[INFO] Successfully plotted {ticker}")

    except Exception as e:
        print(f"[ERROR] Failed to plot {ticker}: {e}")


def plot_worst_tickers(
    sliced_data: pd.DataFrame,
    synthetic_data: dict,
    worst_tickers: list,
    #segments_list: list,
    #filtering: str = None,
    save_path: str = "data/08_reporting/best_ticker_plots"
) -> None:
    """
    Plot original vs. synthetic data for a list of worst-performing tickers.

    Args:
        sliced_data (pd.DataFrame): DataFrame with original sliced time series.
        synthetic_data (dict): Dictionary of synthetic time series per ticker.
        worst_tickers (list): List of tickers to plot.
        segments_dict (dict): Dictionary {ticker: [(start, end), ...]} for highlighting.
        filtering (str): One of ['hp', 'ema', 'ma', 'gaussian', 'none'].
        save_path (str): Directory where plots will be saved.
    """
    for ticker in worst_tickers:
        print(f"\n[DEBUG] Ticker: {ticker}")
        print(f"[DEBUG] Type of sliced_data: {type(sliced_data)}")
        print(f"[DEBUG] Type of synthetic_data[{ticker}]: {type(synthetic_data.get(ticker, None))}")

        if ticker not in synthetic_data:
            print(f"[WARNING] Skipping {ticker} — no synthetic data found.")
            continue

        try:
            plot_orig_vs_synt(
                ticker=ticker,
                sliced_data=sliced_data,
                synthetic_data=synthetic_data,
                output_path=save_path
            )
        except Exception as e:
            print(f"[ERROR] Failed to plot {ticker}: {e}")



def plot_all_worst_tickers_combined(
    sliced_data: pd.DataFrame,
    synthetic_data: dict,
    worst_tickers: list,
    save_path: str = "data/08_reporting/worst_ticker_plots"
) -> None:
    def min_max_normalize(arr):
        arr = np.array(arr)
        if arr.max() == arr.min():
            return np.zeros_like(arr)  # avoid division by zero
        return (arr - arr.min()) / (arr.max() - arr.min())

    plt.figure(figsize=(18, 8))
    color_cycle = plt.cm.tab20.colors  # Up to 20 unique colors
    idx = 0

    for ticker in worst_tickers:
        try:
            if ticker not in synthetic_data or ticker not in sliced_data.columns:
                print(f"[WARNING] Skipping {ticker} — missing data.")
                continue

            orig = sliced_data[ticker].apply(
                lambda x: flatten_and_clean(safe_literal_eval(x) if isinstance(x, str) else x)
            )
            orig = np.concatenate(orig.tolist())
            orig = min_max_normalize(orig)

            #synth = synthetic_data[ticker]
            #synth = np.array(flatten_and_clean(synth))
            #synth = min_max_normalize(synth)

            dates = sliced_data["Date_Sequence"].apply(
                lambda x: safe_literal_eval(x) if isinstance(x, str) else x
            )
            dates = pd.to_datetime(np.concatenate(dates.tolist()))

            color = color_cycle[idx % len(color_cycle)]
            plt.plot(dates[:len(orig)], orig, label=f"{ticker} (Orig)", color=color, linestyle='-')
            #plt.plot(dates[:len(synth)], synth, label=f"{ticker} (Synth)", color=color, linestyle='--')
            idx += 1

        except Exception as e:
            print(f"[ERROR] {ticker} skipped in combined plot: {e}")
            continue

    #plt.title("Worst Tickers: Normalized Original vs. Synthetic")
    plt.title("Tickers: Normalized Original")
    plt.xlabel("Date")
    plt.ylabel("Normalized Value (0–1)")
    plt.legend(loc="upper left", fontsize='small', ncol=2)
    plt.tight_layout()
    os.makedirs(save_path, exist_ok=True)
    #combined_path = os.path.join(save_path, "worst_tickers_combined_normalized.png")
    combined_path = os.path.join(save_path, "best_tickers_combined_normalized.png")
    plt.savefig(combined_path)
    plt.close()
    print(f"[INFO] Saved combined normalized plot at {combined_path}")
    

def detect_changepoints_node(sliced_data: pd.DataFrame, tickers: list) -> dict:
    """
    Detects change points in the time series of each ticker in sliced_data,
    and returns a dictionary of changepoint dates per ticker.
    """
    changepoint_dates = {}

    for ticker in tickers:

        try:
            # Flatten price series
            values = sliced_data[ticker].apply(
                lambda x: flatten_and_clean(safe_literal_eval(x) if isinstance(x, str) else x)
            )
            signal = np.concatenate(values.tolist())

            # Flatten date sequence
            dates = sliced_data["Date_Sequence"].apply(
                lambda x: safe_literal_eval(x) if isinstance(x, str) else x
            )
            date_sequence = pd.to_datetime(np.concatenate(dates.tolist()))

            # Change point detection
            model = rpt.Pelt(model="rbf").fit(signal)
            breakpoints = model.predict(pen=10)  # You can adjust penalty

            # Map breakpoints to dates (excluding the last point, which is end)
            cp_dates = [date_sequence[i] for i in breakpoints[:-1]]
            changepoint_dates[ticker] = [d.strftime("%Y-%m-%d") for d in cp_dates]

        except Exception as e:
            print(f"[ERROR] Skipping {ticker}: {e}")
            continue

    return changepoint_dates


def plot_changepoints(
    sliced_data: pd.DataFrame,
    changepoint_dates: dict,
    save_path: str = "data/08_reporting/changepoint_plots_worst"
) -> None:
    os.makedirs(save_path, exist_ok=True)

    for ticker in changepoint_dates:
        if ticker not in sliced_data.columns:
            print(f"[WARNING] {ticker} not in sliced_data, skipping.")
            continue

        try:
             # Flatten values and dates
            values = sliced_data[ticker].apply(
                lambda x: flatten_and_clean(safe_literal_eval(x) if isinstance(x, str) else x)
            )
            dates = sliced_data["Date_Sequence"].apply(
                lambda x: safe_literal_eval(x) if isinstance(x, str) else x
            )

            flat_values = [v for sublist in values for v in sublist]
            flat_dates = [d for sublist in dates for d in sublist]

            # Remove pairs where value is NaN
            paired = [(d, v) for d, v in zip(flat_dates, flat_values) if pd.notna(v)]
            if not paired:
                print(f"[WARNING] No valid data for {ticker}, skipping.")
                continue

            filtered_dates, filtered_values = zip(*paired)
            signal = pd.Series(filtered_values)
            full_dates = pd.to_datetime(filtered_dates)

            # Plot
            fig, ax = plt.subplots(figsize=(16, 6))
            ax.plot(full_dates, signal, label="Original", color="blue")

            for cp in changepoint_dates[ticker]:
                ax.axvline(pd.to_datetime(cp), color='red', linestyle='--', alpha=0.7)

            ax.set_title(f"{ticker} - Change Points")
            ax.set_xlabel("Date")
            ax.set_ylabel("Value")
            ax.legend()
            fig.autofmt_xdate()

            output_file = os.path.join(save_path, f"{ticker}_changepoints.png")
            plt.tight_layout()
            plt.savefig(output_file)
            plt.close()
            print(f"[INFO] Saved plot: {output_file}")

        except Exception as e:
            print(f"[ERROR] Failed for {ticker}: {e}")
            
from sklearn.linear_model import LinearRegression

def analyze_changepoint_segments(
    sliced_data: pd.DataFrame,
    synthetic_data: dict,
    changepoints_dict: dict
) -> pd.DataFrame:
    
    analysis_result = {}

    for ticker in changepoints_dict:
        try:
            change_dates = changepoints_dict[ticker]
            if ticker not in sliced_data.columns or ticker not in synthetic_data:
                continue

            df = sliced_data[["Date_Sequence", ticker]].copy()

            df["Date_Sequence"] = df["Date_Sequence"].apply(
                lambda x: safe_literal_eval(x) if isinstance(x, str) else x
            )

            df[ticker] = df[ticker].apply(
                lambda x: flatten_and_clean(safe_literal_eval(x) if isinstance(x, str) else x)
            )

            real_segments = []
            synth_segments = []

            for cp_date in change_dates:
                for i, row in df.iterrows():
                    date_sequence = row["Date_Sequence"]
                    if cp_date in date_sequence:
                        real_seq = row[ticker]
                        synth_seq = synthetic_data[ticker][i]  # assumes aligned synthetic data

                        real_segments.append(real_seq)
                        synth_segments.append(flatten_and_clean(synth_seq))

            if real_segments and synth_segments:
                real_means = pd.Series([np.mean(seq) for seq in real_segments])
                synth_means = pd.Series([np.mean(seq) for seq in synth_segments])

                real_stds = pd.Series([np.std(seq) for seq in real_segments])
                synth_stds = pd.Series([np.std(seq) for seq in synth_segments])

                diff_means = real_means - synth_means
                diff_stds = real_stds - synth_stds

                analysis_result[ticker] = {
                    'real_means': real_means.tolist(),
                    'synth_means': synth_means.tolist(),
                    'diff_means': diff_means.tolist(),
                    'real_stds': real_stds.tolist(),
                    'synth_stds': synth_stds.tolist(),
                    'diff_stds': diff_stds.tolist(),
                    'dates': change_dates
                }

        except Exception as e:
            print(f"[ERROR] Failed to analyze segments for {ticker}: {e}")

    return analysis_result


def analyze_price_scale_vs_synthetic_error(
    sliced_data: pd.DataFrame,
    changepoint_segment_analysis: dict
) -> pd.DataFrame:

    results = []

    for ticker in changepoint_segment_analysis:
        try:
            # --- Basic stats across entire real time series ---
            # Flatten all values for that ticker across rows
            real_sequences = sliced_data[ticker].apply(
                lambda x: flatten_and_clean(safe_literal_eval(x) if isinstance(x, str) else x)
            )
            full_series = [item for sublist in real_sequences.tolist() for item in sublist]
            
            mean_price = np.mean(full_series)
            variance = np.var(full_series)
            price_range = np.max(full_series) - np.min(full_series)

            # --- Error stats from changepoint segments ---
            real_means = changepoint_segment_analysis[ticker]['real_means']
            synth_means = changepoint_segment_analysis[ticker]['synth_means']

            if len(real_means) != len(synth_means):
                continue

            mean_abs_error = float(np.mean(np.abs(np.array(real_means) - np.array(synth_means))))

            results.append({
                "ticker": ticker,
                "mean": mean_price,
                "variance": variance,
                "range": price_range,
                "mean_abs_error": mean_abs_error
            })

        except Exception as e:
            print(f"[ERROR] Failed processing {ticker}: {e}")

    return pd.DataFrame(results)


def safe_literal_eval_2(s):
    """
    Safely evaluate a string representation of a list, replacing 'nan' with None first.
    """
    if isinstance(s, str):
        s_clean = re.sub(r'\bnan\b', 'None', s, flags=re.IGNORECASE)
        return ast.literal_eval(s_clean)
    return s  # Already a list or None


def analyze_by_slices(
    sliced_data_20: pd.DataFrame,
    synthetic_data: dict,
    worst_tickers: list
) -> pd.DataFrame:
    """
    Compare original vs synthetic slices and compute similarity metrics.

    Args:
        sliced_data_20: DataFrame with each cell being a list of 20 float values per ticker.
        synthetic_data: Dictionary with tickers as keys, and list of slices as values.
        worst_tickers: List of tickers to compare.

    Returns:
        DataFrame with similarity metrics and original slice characteristics per ticker and slice.
    """
    results = []

    for idx, row in sliced_data_20.iterrows():
        date = row.get("Date")
        date_sequence = row.get("Date_Sequence")

        for ticker in worst_tickers:
            # Load original slice from DataFrame
            orig_slice = safe_literal_eval_2(row.get(ticker, None))

            # Get synthetic slice
            synth_list = synthetic_data.get(ticker)
            if synth_list is None or idx >= len(synth_list):
                continue

            synth_slice = synth_list[idx]

            # If it's nested like [[...]], flatten it
            if isinstance(synth_slice, list) and len(synth_slice) == 1 and isinstance(synth_slice[0], list):
                synth_slice = synth_slice[0]

            # Apply literal_eval if needed
            synth_slice = safe_literal_eval_2(synth_slice)

            if orig_slice is None or synth_slice is None:
                continue

            try:
                orig_array = np.array(orig_slice, dtype=float)
                synth_array = np.array(synth_slice, dtype=float)
            except Exception:
                continue  # Skip malformed data

            # Skip slices that are malformed or contain NaNs
            if len(orig_array) != 20 or len(synth_array) != 20:
                continue
            if np.isnan(orig_array).any() or np.isnan(synth_array).any():
                continue

            # Compute similarity metrics
            mae = mean_absolute_error(orig_array, synth_array)
            mse = mean_squared_error(orig_array, synth_array)
            dtw_distance = dtw(orig_array, synth_array)

            # Compute correlation safely
            try:
                correlation = np.corrcoef(orig_array, synth_array)[0, 1]
            except Exception:
                correlation = np.nan

            # Fit linear regression to extract trend
            x = np.arange(len(orig_array)).reshape(-1, 1)
            orig_model = LinearRegression().fit(x, orig_array)
            synth_model = LinearRegression().fit(x, synth_array)

            orig_slope = orig_model.coef_[0]
            synth_slope = synth_model.coef_[0]
            trend_match = np.sign(orig_slope) == np.sign(synth_slope)

            # Additional characteristics of the original slice
            orig_variance = np.var(orig_array)
            orig_range = np.max(orig_array) - np.min(orig_array)
            orig_autocorr = pd.Series(orig_array).autocorr(lag=1)
            orig_skewness = pd.Series(orig_array).skew()
            orig_kurtosis = pd.Series(orig_array).kurtosis()
            diff_var = np.var(np.diff(orig_array))

            results.append({
                "index": idx,
                "date": date,
                "ticker": ticker,
                "mae": mae,
                "mse": mse,
                "dtw": dtw_distance,
                "correlation": correlation,
                "trend_match": trend_match,
                "orig_variance": orig_variance,
                "orig_range": orig_range,
                "orig_autocorr": orig_autocorr,
                "orig_skewness": orig_skewness,
                "orig_kurtosis": orig_kurtosis,
                "diff_var": diff_var,
            })

    return pd.DataFrame(results)