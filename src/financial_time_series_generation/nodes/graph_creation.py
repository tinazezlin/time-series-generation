
import pandas as pd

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
import resource
from datetime import datetime


def create_graphs(sliced_data: pd.DataFrame, strategy: str = 'natural', filter_tickers: int = None, window_size: int = None) -> dict:
    """
    Transforms sequences in the sliced_data DataFrame into visibility graphs and saves them in one object/file.

    Args:
        sliced_data (pd.DataFrame): DataFrame where each cell (excluding 'Date') contains a sequence of values.
        strategy (str): The strategy for creating the visibility graph. Options are:
                        'natural', 'horizontal', 'ordinal'. Defaults to 'natural'.
        window_size (int): The window size being processed (20 or 60). Used only to label the
                        runtime log entries/filenames correctly; NOT used for any graph-building
                        logic (sliced_data already reflects the chosen window). Optional for
                        backward compatibility, but every pipeline node should pass it -- prior to
                        this fix, the runtime log always wrote its total under the literal key
                        "window_size_20" regardless of which window was actually run, silently
                        overwriting/mislabeling entries across window sizes.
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

    # Choose the visibility graph strategy based on the argument.
    # A FRESH strategy object is built per window (see make_strategy below): the
    # quantile/ordinal builders accumulate per-call state (bins/values), so a shared
    # instance would leak one window's value distribution into every later graph.
    def make_strategy():
        if strategy_name == 'natural':
            return BuildTimeseriesToGraphNaturalVisibilityStrategy().get_strategy()
        elif strategy_name == 'horizontal':
            return BuildTimeseriesToGraphHorizontalVisibilityStrategy().get_strategy()
        elif strategy_name == 'ordinal':
            return BuildTimeseriesToGraphOrdinalPartition(3,2).get_strategy()
        elif strategy_name == 'quantile':
            return BuildTimeseriesToGraphQuantile(4,1).get_strategy()
        else:
            raise ValueError(f"Unknown strategy: {strategy_name}. Choose from 'natural', 'horizontal', 'ordinal' or 'quantile'.")

    # Validate the strategy name up front (raises before the loop if invalid).
    make_strategy()


    graphs = {}
    ticker_times = {}

    # Iterate through each row and column in the DataFrame
    for index, row in sliced_data.iterrows():
        for ticker in sliced_data.columns.drop(['Date', 'Date_Sequence'], errors='ignore'):
            ticker_start_time = time.time()
            sequence = row[ticker]

            # sliced_data's per-ticker sequences may be stored either as
            # JSON-encoded strings (older cached data) or as already-parsed
            # Python lists (observed in the corrected-ticker rerun). The
            # original code only handled the string case (isinstance(sequence,
            # str)), silently skipping every ticker whose value was already a
            # list - producing an empty (5-byte pickle) graphs dict with no
            # error. Matches the same fallback already used in
            # create_multigraphs_fun / create_and_convert_multigraphs_streaming.
            if isinstance(sequence, str):
                try:
                    sequence = json.loads(sequence)  # Safely convert string to list
                except (TypeError, json.JSONDecodeError) as e:
                    print(f"Skipping {ticker} at index {index} due to JSON decode error: {e}")
                    sequence = None

            if isinstance(sequence, list) and all(isinstance(val, (float, int)) for val in sequence):
                try:
                    sequence = [float(value) for value in sequence]  # Ensure all elements are floats

                    # Create the visibility graph (fresh strategy per window)
                    ts_builder = Timeseries(sequence).with_preprocessing(TimeseriesPreprocessing())
                    # Ordinal-partition reconstruction needs a per-window value histogram
                    # (frequencies/bins) attached to the graph; it is only populated by
                    # to_histogram(). Without it, to_sequence() receives None and crashes.
                    if strategy_name == 'ordinal':
                        ts_builder = ts_builder.to_histogram(15)
                    graph = ts_builder.to_graph(make_strategy())

                    # Define the graph name
                    graph_name = f"{ticker}_segment_{index}"

                    # Store the graph in the dictionary
                    graphs[graph_name] = graph

                    print(f"Graph {graph_name} added to dictionary.")

                except (ValueError, TypeError) as e:
                    print(f"Skipping {ticker} at index {index} due to conversion error: {e}")

            ticker_end_time = time.time()
            ticker_times[ticker] = round(ticker_end_time - ticker_start_time, 4)

 # Save per-ticker total times
    log_dir = "data/05_synthetic_data/runtime"
    os.makedirs(log_dir, exist_ok=True)

    window_label = window_size if window_size is not None else "unspecified"
    per_ticker_log_path = os.path.join(log_dir, f"per_ticker_total_times_{strategy_name}_{window_label}.json")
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

    total_times[f"window_size_{window_label}"] = total_elapsed_time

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

        # [MEMDEBUG] pre-graph node count across all tickers' raw sequences for this
        # segment, logged BEFORE the potentially-expensive to_graph/link/combine
        # steps, and flushed immediately so it survives a hard crash (segfault
        # wipes unflushed stdout buffers).
        raw_seq_len_sum = 0
        if multi is not None:
            try:
                raw_seq_len_sum = sum(
                    len(json.loads(row[t])) if isinstance(row[t], str) else len(row[t])
                    for t in used_tickers
                )
            except Exception:
                raw_seq_len_sum = -1
        rss_mb_pre = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f"[MEMDEBUG] segment={index} pre-graph n_tickers={len(used_tickers)} "
              f"raw_seq_len_sum={raw_seq_len_sum} peak_rss_mb={rss_mb_pre:.1f}", flush=True)

        if multi:
            graph = multi.to_graph(strategy) \
                        .link(LinkGraphs().time_cooccurrence()) \
                        .link(LinkNodesWithinGraph().by_value(StrategyLinkingGraphByValueWithinRange(0.5))) \
                        .combine_identical_nodes()

            graph_name = f"multi_segment_{index}"
            multigraphs[graph_name] = graph
            ticker_map[graph_name] = used_tickers

            nx_graph = getattr(graph, "graph", None)
            n_nodes = nx_graph.number_of_nodes() if nx_graph is not None else -1
            n_edges = nx_graph.number_of_edges() if nx_graph is not None else -1
            rss_mb_post = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            print(f"[MEMDEBUG] segment={index} post-graph nodes={n_nodes} edges={n_edges} "
                  f"peak_rss_mb={rss_mb_post:.1f} n_segments_accumulated={len(multigraphs)}", flush=True)
            print(f"Created multigraph {graph_name}", flush=True)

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


def create_and_convert_multigraphs_streaming(window_size: int, sliced_data: pd.DataFrame,
                                              strategy_name: str = 'natural') -> dict:
    """
    Memory-bounded fusion of create_multigraphs_fun + multigraphs_to_timeseries_fun.

    WHY THIS EXISTS: create_multigraphs_fun builds one fully-linked NVMG graph
    per time segment (160 tickers combined, cross-linked via time_cooccurrence +
    by_value range-linking + combine_identical_nodes) and accumulates ALL of
    them in one dict before returning. At window_size=20 each segment graph is
    small enough that this is fine. At window_size=60, [MEMDEBUG] instrumentation
    showed each segment graph costs ~650MB (9000 nodes, ~1.2-1.5M edges - the
    by_value linking step's edge count grows roughly quadratically with node
    count within a segment) and RSS grows PERFECTLY LINEARLY across segments
    with no single-segment blowup - i.e. this is a pure accumulation problem,
    not an inherent memory requirement of the method. It segfaulted (malloc
    returning NULL under RAM+swap exhaustion) around segment ~35-40 of what is
    likely 100+ total segments for the 160-ticker/window=60 dataset.

    This function eliminates the accumulation: for each segment, build+link the
    graph, IMMEDIATELY convert it to its synthetic sequence (the only thing any
    downstream consumer actually needs), append the lightweight sequence to a
    per-ticker accumulator, and drop the heavy graph object before moving to
    the next segment. Peak memory is bounded by ~1 segment's graph (~1GB)
    regardless of how many total segments there are.

    Side benefit / bug fix: the original multigraphs_to_timeseries_fun
    hardcoded `.ts_length(20)` for the generated sequence length, which is
    silently wrong for any window_size != 20 (never previously exposed since
    NVMG had only ever been run at window=20). Here ts_length is correctly set
    to `window_size`.

    Returns:
        dict: {ticker: [sequence_for_segment_0, sequence_for_segment_1, ...]},
        same shape/contract as multigraphs_to_timeseries()'s return value, so
        it's a drop-in replacement for the catalog output
        `ts2g2_visibility_multigraphs_synthetic_data_{window_size}`.
    """
    from ts2g2.core.model import ToSequenceVisitor
    from ts2g2.from_graph.strategy_to_time_sequence import (
        StrategySelectNextNodeRandomWithRestart, StrategyNextValueInNodeRoundRobin
    )

    # Load tickers from the saved file (same convention as create_multigraphs_fun)
    tickers_file = "data/05_synthetic_data/tickers_160.txt"
    saved_tickers = load_tickers(tickers_file)
    filtered_columns = [col for col in sliced_data.columns if col in saved_tickers]
    sliced_data = sliced_data[filtered_columns]

    if strategy_name == 'natural':
        strategy = BuildTimeseriesToGraphNaturalVisibilityStrategy().with_limit(1).get_strategy()
    elif strategy_name == 'horizontal':
        strategy = BuildTimeseriesToGraphHorizontalVisibilityStrategy().with_limit(1).get_strategy()
    elif strategy_name == 'ordinal':
        strategy = BuildTimeseriesToGraphOrdinalPartition(3, 2).get_strategy()
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    timeseries_dict: dict = {}
    per_segment_runtime = {}
    n_segments_total = len(sliced_data)

    overall_start = time.time()

    for index, row in sliced_data.iterrows():
        seg_start_time = time.time()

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
                multi = ts if multi is None else multi.add(ts)

        if multi:
            graph = multi.to_graph(strategy) \
                        .link(LinkGraphs().time_cooccurrence()) \
                        .link(LinkNodesWithinGraph().by_value(StrategyLinkingGraphByValueWithinRange(0.5))) \
                        .combine_identical_nodes()

            # Convert to sequences IMMEDIATELY (same visitor config as
            # multigraphs_to_timeseries_fun's default/natural branch), then let
            # `graph` go out of scope at the end of this iteration instead of
            # accumulating it in a dict for the whole loop's lifetime.
            visitor = ToSequenceVisitor() \
                .next_node_strategy(StrategySelectNextNodeRandomWithRestart().change_graphs_every_x_steps(2)) \
                .next_value_strategy(StrategyNextValueInNodeRoundRobin().skip_every_x_steps(1)) \
                .ts_length(window_size)

            try:
                sequence_result = graph.to_sequence(visitor)
                sequences = sequence_result.sequences
            except Exception as e:
                print(f"[ERROR] Failed to convert multigraph for segment {index}: {e}", flush=True)
                sequences = []

            if len(sequences) != len(used_tickers):
                print(f"[WARNING] Mismatch: {len(sequences)} sequences vs "
                      f"{len(used_tickers)} tickers in segment {index}", flush=True)

            for ticker, sequence in zip(used_tickers, sequences):
                timeseries_dict.setdefault(ticker, []).append(sequence)

            nx_graph = getattr(graph, "graph", None)
            n_nodes = nx_graph.number_of_nodes() if nx_graph is not None else -1
            n_edges = nx_graph.number_of_edges() if nx_graph is not None else -1
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            print(f"[MEMDEBUG-STREAM] segment={index}/{n_segments_total} nodes={n_nodes} "
                  f"edges={n_edges} peak_rss_mb={rss_mb:.1f} n_tickers_so_far={len(timeseries_dict)}",
                  flush=True)

            # Explicitly drop references to the heavy graph before next iteration
            del graph, multi

        per_segment_runtime[f"multi_segment_{index}"] = round(time.time() - seg_start_time, 4)

    total_elapsed_minutes = (time.time() - overall_start) / 60

    log_dir = os.path.join("data", "05_synthetic_data", "runtime")
    os.makedirs(log_dir, exist_ok=True)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    with open(os.path.join(log_dir, f"multigraph_segment_runtimes_streaming_{window_size}_{timestamp_str}.json"), "w") as f:
        json.dump(per_segment_runtime, f, indent=4)

    with open(os.path.join(log_dir, f"multigraph_runtime_streaming_{strategy_name}_{window_size}_{timestamp_str}_160.json"), "w") as f:
        json.dump({
            "strategy_name": strategy_name,
            "window_size": window_size,
            "elapsed_minutes": round(total_elapsed_minutes, 4),
            "n_segments": n_segments_total,
            "n_tickers": len(timeseries_dict),
        }, f, indent=4)

    print(f"[INFO] Streaming NVMG conversion complete: {len(timeseries_dict)} tickers, "
          f"{n_segments_total} segments processed.", flush=True)

    return timeseries_dict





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


