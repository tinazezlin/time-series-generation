
import pandas as pd

import sys
sys.path.append("/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation/src/")

from ts2g2.to_graph.strategy_to_graph import BuildTimeseriesToGraphNaturalVisibilityStrategy
from ts2g2.core.model import Timeseries, TimeseriesPreprocessing
import pandas as pd
import networkx as nx
import json
import os


def create_visibility_graphs(sliced_data: pd.DataFrame) -> dict:
    """
    Transforms sequences in the sliced_data DataFrame into visibility graphs and saves them in one object/file.

    Args:
        sliced_data (pd.DataFrame): DataFrame where each cell (excluding 'Date') contains a sequence of values.
        output_file (str): Path to the file where all graphs will be saved.
    """
    # Initialize the visibility graph strategy
    visibility_strategy = BuildTimeseriesToGraphNaturalVisibilityStrategy().get_strategy()

    graphs = {}

    # Iterate through each row and column in the DataFrame
    for index, row in sliced_data.iterrows():
        for ticker in sliced_data.columns.drop(['Date', 'Date_Sequence'], errors='ignore'):
            sequence = row[ticker]
            if isinstance(sequence, str):
                try:
                    sequence = json.loads(sequence)  # Safely convert string to list
                    sequence = [float(value) for value in sequence]  # Ensure all elements are floats

                    # Create the visibility graph
                    graph = Timeseries(sequence).with_preprocessing(TimeseriesPreprocessing()).to_graph(visibility_strategy)

                    # Define the graph name
                    graph_name = f"{ticker}_segment_{index}"

                    # Store the graph in the dictionary
                    graphs[graph_name] = graph

                    print(f"Graph {graph_name} added to dictionary.")

                except (ValueError, TypeError, json.JSONDecodeError) as e:
                    print(f"Skipping {ticker} at index {index} due to conversion error: {e}")
    
    # Save the graphs dictionary as a pickle object
    return graphs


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


