
import pandas as pd

import sys
sys.path.append("/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation/src/")

from ts2g2.to_graph.strategy_to_graph import BuildTimeseriesToGraphNaturalVisibilityStrategy, BuildTimeseriesToGraphHorizontalVisibilityStrategy, BuildTimeseriesToGraphOrdinalPartition, BuildTimeseriesToGraphQuantile
from ts2g2.core.model import Timeseries, TimeseriesPreprocessing
from ts2g2.to_graph.strategy_linking_graph import StrategyLinkingGraphByValueWithinRange, LinkNodesWithinGraph
from ts2g2.to_graph.strategy_linking_multi_graphs import LinkGraphs
from financial_time_series_generation.nodes.STS import load_tickers
import pandas as pd
import networkx as nx
import json
import os
import time
from datetime import datetime


def create_graphs(sliced_data: pd.DataFrame, strategy: str = 'natural', filter_tickers: int = None) -> dict:
    """
    Transforms sequences in the sliced_data DataFrame into visibility graphs and saves them in one object/file.

    Args:
        sliced_data (pd.DataFrame): DataFrame where each cell (excluding 'Date') contains a sequence of values.
        strategy (str): The strategy for creating the visibility graph. Options are:
                        'natural', 'horizontal', 'ordinal'. Defaults to 'natural'.
    """
    start_time = time.time()  # Start the timer
    strategy_name = strategy

            # ===================JUST FOR TIME EXECUTION MEASURING=================================
    if filter_tickers:
        if filter_tickers == 250:
            tickers_file = "data/05_synthetic_data/tickers.txt"  # Change to tickers.json if needed
        else:
            tickers_file = "data/05_synthetic_data/tickers_160.txt"  # Change to tickers.json if needed
        saved_tickers = load_tickers(tickers_file)
        # Filter sliced data to only include saved tickers
        filtered_columns = [col for col in sliced_data.columns if col in saved_tickers]
        sliced_data = sliced_data[filtered_columns]
        # =====================================================================================

    # Choose the visibility graph strategy based on the argument
    if strategy == 'natural':
        strategy = BuildTimeseriesToGraphNaturalVisibilityStrategy().get_strategy()
    elif strategy == 'horizontal':
        strategy = BuildTimeseriesToGraphHorizontalVisibilityStrategy().get_strategy()
    elif strategy == 'ordinal':
        strategy = BuildTimeseriesToGraphOrdinalPartition(3,2).get_strategy()
    elif strategy == 'quantile':
        strategy = BuildTimeseriesToGraphOrdinalPartition(3,2).get_strategy()
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Choose from 'natural', 'horizontal', 'ordinal' or 'quantile'.")


    graphs = {}
    ticker_times = {}

    # Iterate through each row and column in the DataFrame
    for index, row in sliced_data.iterrows():
        for ticker in sliced_data.columns.drop(['Date', 'Date_Sequence'], errors='ignore'):
            ticker_start_time = time.time()
            sequence = row[ticker]
            if isinstance(sequence, str):
                try:
                    sequence = json.loads(sequence)  # Safely convert string to list
                    sequence = [float(value) for value in sequence]  # Ensure all elements are floats

                    # Create the visibility graph
                    graph = Timeseries(sequence).with_preprocessing(TimeseriesPreprocessing()).to_graph(strategy)

                    # Define the graph name
                    graph_name = f"{ticker}_segment_{index}"

                    # Store the graph in the dictionary
                    graphs[graph_name] = graph

                    print(f"Graph {graph_name} added to dictionary.")

                except (ValueError, TypeError, json.JSONDecodeError) as e:
                    print(f"Skipping {ticker} at index {index} due to conversion error: {e}")

            ticker_end_time = time.time()
            ticker_times[ticker] = round(ticker_end_time - ticker_start_time, 4)

 # Save per-ticker total times
    log_dir = "data/05_synthetic_data/runtime"
    os.makedirs(log_dir, exist_ok=True)

    per_ticker_log_path = os.path.join(log_dir, f"per_ticker_total_times_{strategy_name}.json")
    if os.path.exists(per_ticker_log_path):
        with open(per_ticker_log_path, "r") as f:
            existing_ticker_times = json.load(f)
    else:
        existing_ticker_times = {}

    existing_ticker_times.update(ticker_times)

    with open(per_ticker_log_path, "w") as f:
        json.dump(existing_ticker_times, f, indent=4)

    # Save total runtime
    total_runtime_log_path = os.path.join(log_dir, f"{strategy_name}_graphs_runtime_log.json")
    total_elapsed_time = round(time.time() - start_time, 4)

    total_times = {}
    if os.path.exists(total_runtime_log_path):
        with open(total_runtime_log_path, "r") as f:
            total_times = json.load(f)

    total_times["window_size_20"] = total_elapsed_time

    with open(total_runtime_log_path, "w") as f:
        json.dump(total_times, f, indent=4)

    print(f"\n[INFO] Created {len(graphs)} graphs.")
    print(f"[INFO] Total execution time: {total_elapsed_time:.2f} seconds")
    print(f"[INFO] Per-ticker runtimes saved to: {per_ticker_log_path}")

    return graphs

# MULTIGRAPHS
def create_multigraphs_fun(sliced_data: pd.DataFrame, strategy_name: str = 'natural') -> dict:
    """
    Creates one multi-graph per row (time window), combining all ticker sequences in that row.

    Args:
        sliced_data (pd.DataFrame): Each cell contains a sequence of values (as list or JSON string).
        strategy_name (str): Strategy for visibility graph construction.

    Returns:
        dict: A dictionary with one composite graph per time window.
    """

    # Load tickers from the saved file
    tickers_file = "data/05_synthetic_data/tickers_160.txt"  # Change to tickers.json if needed
    saved_tickers = load_tickers(tickers_file)

    # Filter sliced data to only include saved tickers
    filtered_columns = [col for col in sliced_data.columns if col in saved_tickers]
    sliced_data = sliced_data[filtered_columns]

    # Select strategy
    if strategy_name == 'natural':
        strategy = BuildTimeseriesToGraphNaturalVisibilityStrategy().with_limit(1).get_strategy()
    elif strategy_name == 'horizontal':
        strategy = BuildTimeseriesToGraphHorizontalVisibilityStrategy().with_limit(1).get_strategy()
    elif strategy_name == 'ordinal':
        strategy = BuildTimeseriesToGraphOrdinalPartition(3, 2).get_strategy()
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    multigraphs = {}
    ticker_map = {}
    per_segment_runtime = {}

    for index, row in sliced_data.iterrows():
        start_time = time.time()

        multi = None
        used_tickers = []
        for ticker in sliced_data.columns.drop(['Date', 'Date_Sequence'], errors='ignore'):
            sequence = row[ticker]
            if isinstance(sequence, str):
                try:
                    sequence = json.loads(sequence)
                except json.JSONDecodeError:
                    print(f"Invalid JSON at row {index}, ticker {ticker}")
                    continue

            if isinstance(sequence, list) and all(isinstance(val, (float, int)) for val in sequence):
                ts = Timeseries(sequence).with_preprocessing(TimeseriesPreprocessing())
                used_tickers.append(ticker)
                if multi is None:
                    multi = ts
                else:
                    multi = multi.add(ts)

        if multi:
            graph = multi.to_graph(strategy) \
                        .link(LinkGraphs().time_cooccurrence()) \
                        .link(LinkNodesWithinGraph().by_value(StrategyLinkingGraphByValueWithinRange(0.5))) \
                        .combine_identical_nodes()

            graph_name = f"multi_segment_{index}"
            multigraphs[graph_name] = graph
            ticker_map[graph_name] = used_tickers 
            print(f"Created multigraph {graph_name}")
        
        end_time = time.time()
        segment_name = f"multi_segment_{index}"
        per_segment_runtime[segment_name] = round(end_time - start_time, 4)

    # Save per-segment runtime log
    log_dir = os.path.join("data", "05_synthetic_data", "runtime")
    os.makedirs(log_dir, exist_ok=True)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"multigraph_segment_runtimes_{timestamp_str}.json"
    log_path = os.path.join(log_dir, log_filename)

    with open(log_path, "w") as f:
        json.dump(per_segment_runtime, f, indent=4)


    return multigraphs, ticker_map

def create_multigraphs(window_size: int, sliced_data: pd.DataFrame, strategy_name: str = 'natural') -> dict:

    # Start time tracking
    start_time = time.time()
    start_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    multigraphs, ticker_map = create_multigraphs_fun(sliced_data, strategy_name)

    # End time tracking
    end_time = time.time()
    end_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elapsed_minutes = (end_time - start_time) / 60

    # Create a dictionary to store the runtime info
    runtime_log = {
        "strategy_name": strategy_name,
        "window_size": window_size,
        "start_time": start_timestamp,
        "end_time": end_timestamp,
        "elapsed_minutes": round(elapsed_minutes, 4)
    }

    # Set path and save JSON file
    log_dir = os.path.join("data", "05_synthetic_data", "runtime")
    os.makedirs(log_dir, exist_ok=True)

     # Runtime log filename
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"multigraph_runtime_{strategy_name}_{window_size}_{timestamp_str}_160.json"
    log_path = os.path.join(log_dir, log_filename)

    # Save JSON log
    with open(log_path, "w") as f:
        json.dump(runtime_log, f, indent=4)

    print(f"Runtime log saved to: {log_path}")  # Optional, for checking during dev

    return multigraphs, ticker_map





def save_all_graphs_in_one_file(graphs: dict, output_file: str):
    """
    Saves all visibility graphs into one file in adjacency list format.
    
    Args:
        graphs (dict): A dictionary of graphs where the key is the graph name.
        output_file (str): Path to the file where graphs will be saved.
    """
    try:
        with open(output_file, 'w', encoding='utf-8') as f:  # Open file in text mode with encoding
            for graph_name, graph in graphs.items():
                f.write(f"# {graph_name}\n")  # Optional comment with graph name
                # Accessing the networkx Graph inside the TimeGraph object
                if hasattr(graph, 'graph'):  # Ensure the 'graph' attribute exists
                    # Convert the adjacency list to a string and write to file
                    adjlist_str = '\n'.join(nx.generate_adjlist(graph.graph, delimiter=' '))
                # f.write(f"# {graph_name}\n")  # Adding graph name as a comment
                    f.write(adjlist_str + '\n')  # Write the adjacency list as a string
                else:
                    print(f"Error: {graph_name} does not have a 'graph' attribute.")
        print(f"Graphs saved successfully to {output_file}.")
    except Exception as e:
        print(f"Error saving graphs to file: {e}")


def save_graphs_by_segment(graphs: dict, sliced_data: pd.DataFrame, segment_definitions: dict, output_directory: str):
    """
    Saves visibility graphs into period-based folders based on segment date range.

    Args:
        graphs (dict): A dictionary of graphs where the key is the graph name.
        sliced (pd.DataFrame): DataFrame containing segment data with 'Date' column.
        segment_definitions (dict): Dictionary defining start and end dates for each segment.
        output_directory (str): Path where graphs will be saved.
    """
    # Convert 'Date' to datetime
    sliced_data['Date'] = pd.to_datetime(sliced_data['Date'])

    # Function to match a date to its period
    def match_period_to_segment(date, segment_definitions):
        for period_name, (start_date, end_date) in segment_definitions.items():
            start_date = pd.to_datetime(start_date)
            end_date = pd.to_datetime(end_date)
            if start_date <= date <= end_date:
                return period_name
        return None  # If no match found

    # Create a dictionary to store which segment belongs to which period
    segments_by_period = {}
    for index, row in sliced_data.iterrows():
        segment_period = match_period_to_segment(row['Date'], segment_definitions)
        if segment_period:
            if segment_period not in segments_by_period:
                segments_by_period[segment_period] = []
            segments_by_period[segment_period].append(index)

    # Saving the graphs based on periods and segments
    try:
        for period_name, indices in segments_by_period.items():
            # Create a directory for the period
            period_dir = os.path.join(output_directory, period_name)
            os.makedirs(period_dir, exist_ok=True)

            # For each segment in the period, save the corresponding graph
            for segment_index in indices:
                # Assuming each graph name contains the segment index
                segment_file = os.path.join(period_dir, f"segment_{segment_index}.txt")
                for graph_name, graph in graphs.items():
                    # Extract the segment number from the graph name
                    parts = graph_name.split("_")
                    if parts[-1] == str(segment_index):  # Ensure exact match
                        with open(segment_file, 'a', encoding='utf-8') as f:
                            f.write(f"# {graph_name}\n")
                            if hasattr(graph, 'graph'):
                                adjlist_str = '\n'.join(nx.generate_adjlist(graph.graph, delimiter=' '))
                                f.write(adjlist_str + '\n')

        print(f"Graphs saved successfully to {output_directory}.")
    
    except Exception as e:
        print(f"Error saving graphs: {e}")


