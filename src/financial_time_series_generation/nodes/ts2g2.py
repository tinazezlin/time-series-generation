
from ts2g2.core.model import Timeseries, TimeseriesPreprocessingSegmentation, ToSequenceVisitor
from ts2g2.from_graph.strategy_to_time_sequence import StrategySelectNextNodeRandomWithRestart, StrategyNextValueInNodeRoundRobin

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
from statsmodels.tsa.filters import hp_filter
import ast

import numpy as np
import os
import hashlib


def convert_to_short_hash(name: str) -> str:
    return hashlib.md5(name.encode()).hexdigest()[:5] 

def graphs_to_timeseries(graphs_dict: dict) -> dict:
    """
    Convert visibility graphs back into time series data, returning separate sequences for each graph.

    Args:
        graphs_dict (dict): Dictionary where keys are in the format '{ticker}_segment_{index}',
                            and values are corresponding graph objects.

    Returns:
        dict: Dictionary where keys are ticker names and values are lists of sequences for each graph.
    """
    # Group graphs by ticker name
    grouped_graphs = {}
    for key, g in graphs_dict.items():
        series_name = key.rsplit('_segment_', 1)[0]  # Extract ticker name
        if series_name not in grouped_graphs:
            grouped_graphs[series_name] = []
        grouped_graphs[series_name].append(g)

    # Convert graphs to time series
    timeseries_dict = {}
    for ticker, graph_list in grouped_graphs.items():
        time_series_list = []
        for g in graph_list:
            seq = g.to_sequence(
                ToSequenceVisitor()
                .next_node_strategy(StrategySelectNextNodeRandomWithRestart())
                .next_value_strategy(StrategyNextValueInNodeRoundRobin().skip_every_x_steps(1))
                .ts_length(len(g.graph))
            )
            time_series_list.append(seq.sequences)  # Add individual sequence

        # Store each graph's sequences separately
        timeseries_dict[ticker] = time_series_list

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
    # Convert string representations of lists into actual lists
    sliced_data["Date_Sequence"] = sliced_data["Date_Sequence"].apply(ast.literal_eval)
    # Now flatten and convert to datetime
    date_sequences = np.concatenate(sliced_data["Date_Sequence"].tolist())
    dates = pd.to_datetime(date_sequences)

    # Convert string representation of list to actual list
    orig_data = sliced_data[ticker].apply(ast.literal_eval)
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