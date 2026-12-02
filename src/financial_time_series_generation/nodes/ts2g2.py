
from ts2g2.core.model import Timeseries, TimeseriesPreprocessingSegmentation, ToSequenceVisitor, ToSequenceVisitorOrdinalPartition, ToSequenceVisitorQuantile
from ts2g2.from_graph.strategy_to_time_sequence import StrategySelectNextNodeRandomWithRestart, StrategyNextValueInNodeRoundRobin, StrategyNextValueInNodeOrdinalPartition, StrategyNextValueInNodeQuantile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
from statsmodels.tsa.filters import hp_filter
import ast
import time
import json

import numpy as np
import os
import hashlib


def convert_to_short_hash(name: str) -> str:
    return hashlib.md5(name.encode()).hexdigest()[:5] 

def graphs_to_timeseries(graphs_dict: dict, strategy: str = 'natural') -> dict:
    """
    Convert visibility graphs back into time series data.

    Args:
        graphs_dict (dict): Dictionary where keys are in the format '{ticker}_segment_{index}',
                            and values are corresponding graph objects.
        ordinal_partition (bool): Whether to use the ordinal partition sequence strategy.

    Returns:
        dict: Dictionary where keys are ticker names and values are lists of sequences for each graph.
    """

    start_time = time.time()  # Start the timer

    # Group graphs by ticker name
    grouped_graphs = {}
    for key, g in graphs_dict.items():
        series_name = key.rsplit('_segment_', 1)[0]  # Extract ticker name
        if series_name not in grouped_graphs:
            grouped_graphs[series_name] = []
        grouped_graphs[series_name].append(g)

    # Convert graphs to time series
    timeseries_dict = {}
    ticker_times = {}

    for ticker, graph_list in grouped_graphs.items():
        ticker_start_time = time.time()
        time_series_list = []
        for g in graph_list:
            if strategy == 'ordinal':
                seq = g.to_sequence(
                    ToSequenceVisitorOrdinalPartition()
                    .next_node_strategy(StrategySelectNextNodeRandomWithRestart())
                    .next_value_strategy(StrategyNextValueInNodeOrdinalPartition())
                    .ts_length(len(g.graph))
                )
            elif strategy == 'quantile':
                seq = g.to_sequence(
                    ToSequenceVisitorQuantile()
                    .next_node_strategy(StrategySelectNextNodeRandomWithRestart())
                    .next_value_strategy(StrategyNextValueInNodeQuantile())
                    .ts_length(len(g.graph))
                )

            else:
                seq = g.to_sequence(
                    ToSequenceVisitor()
                    .next_node_strategy(StrategySelectNextNodeRandomWithRestart())
                    .next_value_strategy(StrategyNextValueInNodeRoundRobin().skip_every_x_steps(1))
                    .ts_length(len(g.graph))
                )

            time_series_list.append(seq.sequences)  # Add individual sequence

        # Store each graph's sequences separately
        timeseries_dict[ticker] = time_series_list
        ticker_end_time = time.time()
        ticker_times[ticker] = round(ticker_end_time - ticker_start_time, 4)
    
    # Merge with existing per-ticker graph creation times.
    # Project-relative path (Kedro runs from the project root); created if absent.
    log_dir = os.path.join("data", "05_synthetic_data", "runtime")
    os.makedirs(log_dir, exist_ok=True)
    per_ticker_log_path = os.path.join(log_dir, f"per_ticker_total_times_{strategy}.json")

    if os.path.exists(per_ticker_log_path):
        with open(per_ticker_log_path, "r") as f:
            existing_ticker_times = json.load(f)
    else:
        existing_ticker_times = {}

    # Combine times
    for ticker, new_time in ticker_times.items():
        existing_time = existing_ticker_times.get(ticker, 0)
        combined_time = round(existing_time + new_time, 4)
        existing_ticker_times[ticker] = combined_time

    with open(per_ticker_log_path, "w") as f:
        json.dump(existing_ticker_times, f, indent=4)

    end_time = time.time()  # End the timer
    elapsed_time = end_time - start_time  # Compute elapsed time in seconds

    log_file_path = os.path.join(log_dir, "ts2g2_horizontal_runtime_log.json")
    
    # Create a dictionary to store execution times
    runtime_data = {}
    if os.path.exists(log_file_path):
        with open(log_file_path, "r") as f:
            runtime_data = json.load(f)  # Load existing log if it exists

    # Store runtime for the current execution
    runtime_data[f"window_size_20"] = elapsed_time

    with open(log_file_path, "w") as f:
        json.dump(runtime_data, f, indent=4)  # Save to JSON file

    return timeseries_dict


def multigraphs_to_timeseries_fun(multigraphs_dict: dict, ticker_map: dict, 
                              ordinal_partition: bool = False, quantile: bool = False) -> dict:
    """
    Convert multigraphs back into time series sequences per ticker.

    Args:
        multigraphs_dict (dict): Dictionary where keys are dates (or other segment IDs)
                                 and values are combined multigraph objects.
        ticker_map (dict): Dictionary mapping each key in multigraphs_dict to the list of tickers used to build it.
        ordinal_partition (bool): Use the ordinal partition sequence strategy.
        quantile (bool): Use the quantile partition sequence strategy.

    Returns:
        dict: Dictionary where keys are ticker names and values are lists of sequences across dates.
    """
    timeseries_dict = {}
    runtime_per_multigraph = {}

    print(f"[INFO] Starting conversion of {len(multigraphs_dict)} multigraphs.")
    print(f"[DEBUG] ticker_map keys: {list(ticker_map.keys())}")
    print(f"[DEBUG] multigraphs_dict keys: {list(multigraphs_dict.keys())}")



    for date_key, multigraph in multigraphs_dict.items():
        print(f"\n[INFO] Processing graph: {date_key}")

        start_time = time.time()

        tickers = ticker_map.get(date_key, [])
        if not tickers:
            print(f"[WARNING] No tickers found for graph {date_key}. Skipping...")
            continue
        else:
            print(f"[DEBUG] Tickers for {date_key}: {tickers}")

        try:
            if ordinal_partition:
                visitor = ToSequenceVisitorOrdinalPartition() \
                    .next_node_strategy(StrategySelectNextNodeRandomWithRestart()) \
                    .next_value_strategy(StrategyNextValueInNodeOrdinalPartition()) \
                    .ts_length(20)
            elif quantile:
                visitor = ToSequenceVisitorQuantile() \
                    .next_node_strategy(StrategySelectNextNodeRandomWithRestart()) \
                    .next_value_strategy(StrategyNextValueInNodeQuantile()) \
                    .ts_length(20)
            else:
                visitor = ToSequenceVisitor() \
                    .next_node_strategy(StrategySelectNextNodeRandomWithRestart().change_graphs_every_x_steps(2)) \
                    .next_value_strategy(StrategyNextValueInNodeRoundRobin().skip_every_x_steps(1)) \
                    .ts_length(20)

            sequence_result = multigraph.to_sequence(visitor)
            sequences = sequence_result.sequences

            print(f"[DEBUG] Extracted {len(sequences)} sequences for graph {date_key}")

        except Exception as e:
            print(f"[ERROR] Failed to convert multigraph {date_key}: {e}")
            continue

        if len(sequences) != len(tickers):
            print(f"[WARNING] Mismatch: {len(sequences)} sequences vs {len(tickers)} tickers in {date_key}")

        for ticker, sequence in zip(tickers, sequences):
            print(f"[DEBUG] Assigning sequence to ticker: {ticker}")
            start_ticker_time = time.time()

            if ticker not in timeseries_dict:
                timeseries_dict[ticker] = []
            timeseries_dict[ticker].append(sequence)

        # End time tracking for this graph
        elapsed_time = round(time.time() - start_time, 4)
        runtime_per_multigraph[date_key] = elapsed_time
    
    # Save runtime per multigraph
    log_dir = os.path.join("data", "05_synthetic_data", "runtime")
    os.makedirs(log_dir, exist_ok=True)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"per_multigraph_runtime_{timestamp_str}.json"
    log_path = os.path.join(log_dir, log_filename)

    with open(log_path, "w") as f:
        json.dump(runtime_per_multigraph, f, indent=4)

    print(f"\n[INFO] Completed conversion. Total tickers: {len(timeseries_dict)}")
    print(f"[INFO] Runtime per multigraph saved to: {log_path}")

    return timeseries_dict


def multigraphs_to_timeseries(multigraphs_dict: dict, ticker_map: dict, 
                              ordinal_partition: bool = False, quantile: bool = False) -> dict:
    start_time = time.time()
    start_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    timeseries_dict = multigraphs_to_timeseries_fun(multigraphs_dict, ticker_map, ordinal_partition, quantile)

    end_time = time.time()
    end_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elapsed_minutes = (end_time - start_time) / 60

    runtime_log = {
        "start_time": start_timestamp,
        "end_time": end_timestamp,
        "elapsed_minutes": round(elapsed_minutes, 4)
    }

    log_dir = os.path.join("data", "05_synthetic_data", "runtime")
    os.makedirs(log_dir, exist_ok=True)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"ts_multigraph_runtime_natural_20_{timestamp_str}.json")
    ticker_log_path = os.path.join(log_dir, f"ts_ticker_runtime_natural_20_{timestamp_str}.json")

    with open(log_path, "w") as f:
        json.dump(runtime_log, f, indent=4)

    print(f"[INFO] Runtime log saved to: {log_path}")
    print(f"[INFO] Ticker-wise runtime saved to: {ticker_log_path}")

    return timeseries_dict
        



def plot_original_vs_synthetic(sliced_data: pd.DataFrame, synthetic_data: dict, ticker: str, 
                                segments: list, filtering: str, save_path: str) -> None:
    """
    Kedro node for plotting original vs. synthetic time series.

    Args:
        sliced_data (pd.DataFrame): Stock data for original time series, segmented by 20 days.
        synthetic_data (dict): Dictionary with tickers as keys and synthetic 20-day segments.
        ticker (str): Stock ticker to plot.
        segments (list): List of (start, end) tuples for highlighting.
        filtering (str): Filtering method ('ma', 'ema', 'hp', 'gaussian').
        output_dir (str): Directory to save plots.
    """
    # Prepare the original time series (from sliced_data)
    # Convert string representations of lists into actual lists. Guard with
    # isinstance(x, str): Date_Sequence can already be actual list objects
    # (not string-serialized) depending on how sliced_data was produced/cached,
    # in which case ast.literal_eval would crash with "malformed node or string"
    # since it expects a string to parse, not an already-parsed list.
    sliced_data["Date_Sequence"] = sliced_data["Date_Sequence"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )
    # Now flatten and convert to datetime
    date_sequences = np.concatenate(sliced_data["Date_Sequence"].tolist())
    dates = pd.to_datetime(date_sequences)

    # Convert string representation of list to actual list.
    # Use safe_eval (not ast.literal_eval) because the series can contain bare
    # `nan` tokens, which ast.literal_eval cannot parse.
    from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval
    orig_data = sliced_data[ticker].apply(lambda x: safe_eval(x) if isinstance(x, str) else x)
    seq_len = len(orig_data[0])
    orig_data = np.concatenate(orig_data.tolist())

    # Filter the original data
    if filtering == 'hp':
        cycle, trend = hp_filter.hpfilter(orig_data, lamb=14400)  # Adjust lambda if necessary
        filtered_data = trend
    elif filtering == 'ema':
        filtered_data = pd.DataFrame(orig_data).ewm(span=20, adjust=False).mean().to_numpy()
    elif filtering == 'ma':
        filtered_data = pd.Series(orig_data).rolling(window=20, min_periods=1, center=True).mean().values
    elif filtering == 'gaussian':
        filtered_data = gaussian_filter1d(orig_data, sigma=3)  # Adjust sigma for smoothing strength
    else:
        filtered_data = orig_data  # If no filtering, use original data

    # Prepare synthetic data (from synthetic_data dictionary)
    synthetic_series = np.concatenate(synthetic_data[ticker]).flatten()    # Directly concatenate the list of segments

    # Filter synthetic data
    if filtering == 'hp':
        cycle, trend = hp_filter.hpfilter(synthetic_series, lamb=14400)
        filtered_synthetic_data = trend
    elif filtering == 'ema':
        filtered_synthetic_data = pd.DataFrame(synthetic_series).ewm(span=20, adjust=False).mean().to_numpy()
    elif filtering == 'ma':
        filtered_synthetic_data = pd.Series(synthetic_series).rolling(window=20, min_periods=1, center=True).mean().values
    elif filtering == 'gaussian':
        filtered_synthetic_data = gaussian_filter1d(synthetic_series, sigma=3)
    else:
        filtered_synthetic_data = synthetic_series

    # Align series lengths before plotting. The synthetic series can be shorter than
    # the original when a window was dropped during graph creation/reconstruction
    # (e.g. a segment containing NaNs is skipped), which leaves dates/orig_data and
    # synthetic_series with mismatched lengths. Truncate everything to the common
    # leading length so the overlay plot is valid.
    n = min(len(dates), len(orig_data), len(synthetic_series))
    if len(synthetic_series) != len(orig_data):
        print(f"[WARN] Length mismatch for ticker {ticker}: original={len(orig_data)}, "
              f"synthetic={len(synthetic_series)}. Truncating both to {n} for plotting.")
    dates = dates[:n]
    orig_data = orig_data[:n]
    synthetic_series = synthetic_series[:n]
    if filtered_data is not None:
        filtered_data = filtered_data[:n]
    if filtered_synthetic_data is not None:
        filtered_synthetic_data = filtered_synthetic_data[:n]

    # Plot the original and synthetic time series
    plt.figure(figsize=(15, 6))
    plt.plot(dates,orig_data, label='Original Time Series', color='#a1c9e2', linestyle='--', marker='')
    if filtered_data is not None:
        plt.plot(dates,filtered_data, label='Original Time Series - filtered', color='#4682b4', linestyle='-', marker='')
    plt.plot(dates,synthetic_series, label='Time Series from Graph', color='#f7c9e3', linestyle='--', marker='')
    if filtered_synthetic_data is not None:
        plt.plot(dates, filtered_synthetic_data, label='Time Series from Graph - filtered', color='#e377c2', linestyle='-', marker='')

    # Convert segment start and end dates to datetime objects
    segments = [(datetime.strptime(start, "%Y-%m-%d"), datetime.strptime(end, "%Y-%m-%d")) for start, end in segments]

    # Add vertical lines for the start and end of each segment
    """ for start, end in segments:
        plt.axvline(x=start, color='green', linestyle='--', label=f'Segment Start {start}' if start == segments[0][0] else None) """
    # Add vertical lines for the start and end of each segment
    for i, (start, end) in enumerate(segments):
        # Only label the first segment start
        label = f'Segment Start' if i == 0 else None
        plt.axvline(x=start, color='green', linestyle='--', label=label)

    # Formatting
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.title(f"Original vs. Graph-Converted Time Series for {convert_to_short_hash(ticker)} (window size = {seq_len} days)")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    # Ensure the save directory exists
    os.makedirs(save_path, exist_ok=True)
    save_file = os.path.join(save_path, f"plot_{ticker}_{seq_len}.png")

    # Save the figure
    plt.savefig(save_file, dpi=300, bbox_inches='tight')
    plt.close()