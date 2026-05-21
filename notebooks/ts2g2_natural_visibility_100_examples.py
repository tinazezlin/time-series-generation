from ts2g2.to_graph.strategy_to_graph import BuildTimeseriesToGraphNaturalVisibilityStrategy, BuildTimeseriesToGraphHorizontalVisibilityStrategy, BuildTimeseriesToGraphOrdinalPartition, BuildTimeseriesToGraphQuantile
from ts2g2.core.model import Timeseries, TimeseriesPreprocessing
from ts2g2.to_graph.strategy_linking_graph import StrategyLinkingGraphByValueWithinRange, LinkNodesWithinGraph
from ts2g2.to_graph.strategy_linking_multi_graphs import LinkGraphs
from ts2g2.core.model import Timeseries, TimeseriesPreprocessingSegmentation, ToSequenceVisitor, ToSequenceVisitorOrdinalPartition, ToSequenceVisitorQuantile
from ts2g2.from_graph.strategy_to_time_sequence import StrategySelectNextNodeRandomWithRestart, StrategyNextValueInNodeRoundRobin, StrategyNextValueInNodeOrdinalPartition, StrategyNextValueInNodeQuantile
import pandas as pd
import networkx as nx
import json
import os
import time
from datetime import datetime
import ast

def load_tickers(file_path):
    """Loads tickers from a saved file (either txt or json)."""
    if file_path.endswith(".txt"):
        with open(file_path, "r") as file:
            tickers = [line.strip() for line in file.readlines()]
    elif file_path.endswith(".json"):
        with open(file_path, "r") as file:
            tickers = json.load(file)
    else:
        raise ValueError("Unsupported file format. Use .txt or .json")
    
    return set(tickers)  # Convert to set for fast lookup


def generate_graphs_and_synthetic_timeseries(
    sliced_data: pd.DataFrame,
    ticker: str = 'BAC',
    strategy: str = 'natural',
    n_iterations: int = 100
) -> dict:
    """
    Generates 100 synthetic time series by generating a synthetic version
    of each slice per iteration and concatenating the results.

    Args:
        sliced_data (pd.DataFrame): DataFrame with time series slices per ticker.
        ticker (str): Ticker to process.
        strategy (str): Graph generation strategy.
        n_iterations (int): Number of synthetic full time series to generate.

    Returns:
        dict: {
            "dates": [...],
            "original_series": [...],
            "synthetic_series": [
                [...],  # synthetic version 1
                [...],  # synthetic version 2
                ...
            ]
        }
    """
    if strategy == 'natural':
        strategy_func = BuildTimeseriesToGraphNaturalVisibilityStrategy().get_strategy()
    elif strategy == 'horizontal':
        strategy_func = BuildTimeseriesToGraphHorizontalVisibilityStrategy().get_strategy()
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Step 1: Prepare original series
    original_series = []
    full_dates = []
    valid_slices = []

    for index, row in sliced_data.iterrows():
        try:
            # Parse sequence
            sequence = row[ticker]
            if isinstance(sequence, str):
                sequence = json.loads(sequence)
            sequence = [float(val) for val in sequence]

            # Parse dates
            date_sequence = row["Date_Sequence"]
            if isinstance(date_sequence, str):
                date_sequence = ast.literal_eval(date_sequence)

            # Store valid slices
            valid_slices.append(sequence)
            original_series.extend(sequence)
            full_dates.extend(date_sequence)

        except (ValueError, TypeError, json.JSONDecodeError, SyntaxError) as e:
            print(f"Skipping index {index} due to error: {e}")

    # Step 2: Create 100 synthetic versions
    synthetic_series = []

    for i in range(n_iterations):
        print(f"\nGenerating synthetic full series {i+1}/{n_iterations}")
        synthetic_full = []

        for slice_index, slice_sequence in enumerate(valid_slices):
            try:
                ts = Timeseries(slice_sequence).with_preprocessing(TimeseriesPreprocessing())
                graph = ts.to_graph(strategy_func)

                seq = graph.to_sequence(
                    ToSequenceVisitor()
                    .next_node_strategy(StrategySelectNextNodeRandomWithRestart())
                    .next_value_strategy(StrategyNextValueInNodeRoundRobin().skip_every_x_steps(1))
                    .ts_length(len(graph.graph))
                )

                synthetic_full.extend(seq.sequences)

            except Exception as e:
                print(f"  Slice {slice_index} failed in iteration {i}: {e}")
                synthetic_full.extend([0.0] * len(slice_sequence))  # fallback with zeros

        #synthetic_series.append(synthetic_full)
        synthetic_series.append({
            "iteration": i,
            "values": synthetic_full
        })

    return {
        "dates": full_dates,
        "original_series": original_series,
        "synthetic_series": synthetic_series
    }
    
    


import json
import pandas as pd

sliced_data = pd.read_csv('data/03_sliced_data/sliced_data_20.csv')

results = generate_graphs_and_synthetic_timeseries(sliced_data, ticker='AXP', strategy='natural', n_iterations=100)

with open("ts2g2_natural_visibility_100_examples.json", "w") as f:
    json.dump(results, f)