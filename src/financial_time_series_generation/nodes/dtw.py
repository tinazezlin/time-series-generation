from dtaidistance import dtw
import numpy as np
import pandas as pd

def z_normalize(series):
    """
    Apply Z-normalization to a given time series.
    """
    series = np.array(series)
    mean = np.mean(series)
    std = np.std(series)
    return (series - mean) / std if std > 0 else series - mean  # Avoid division by zero


def compute_dtw_distances(stock_data: pd.DataFrame) -> dict:
    """
    Compute DTW distances between stock price time series after Z-normalization.

    Args:
        stock_data (pd.DataFrame): DataFrame where each column is a stock ticker and rows are time series values.

    Returns:
        dict: Contains DTW distance matrix and most similar pairs.
    """
    # Generate time series and names
    stock_data.drop(index=stock_data.index[0], axis=0, inplace=True)
    stock_data = stock_data.drop(columns=['Date'])
    stock_data = stock_data.apply(pd.to_numeric, errors='coerce') 
    stock_data = stock_data.dropna(axis=1, how='all')
    #names = stock_data.columns

    tickers = stock_data.columns
    timeseries = [z_normalize(stock_data[col].dropna().values) for col in tickers]

    # Remove empty time series (i.e., those that became empty after dropna)
    valid_indices = [i for i, ts in enumerate(timeseries) if len(ts) > 0]
    tickers = [tickers[i] for i in valid_indices]
    timeseries = [timeseries[i] for i in valid_indices]

    """ timeseries = []

    for col in stock_data.columns:
        stock_data[col] = pd.to_numeric(stock_data[col], errors='coerce')

    for col_name, col_values in stock_data.items():  # `.iteritems()` for older Pandas versions
        cleaned_values = stock_data[col_name].dropna().tolist() 
        timeseries.append(cleaned_values) """

    # Compute DTW distance matrix
    dist_matrix = dtw.distance_matrix_fast(timeseries)
    
    # Convert the distance matrix to a DataFrame and set the names as row and column labels
    dist_matrix_df = pd.DataFrame(dist_matrix, index=tickers, columns=tickers)
    
    
    # Flatten the distance matrix and sort by distance to find the most similar pairs
    dist_flat = dist_matrix_df.unstack().reset_index()
    dist_flat.columns = ['TimeSeries1', 'TimeSeries2', 'Distance']
    # Filter out self-comparisons (diagonal elements)
    dist_flat = dist_flat[dist_flat['TimeSeries1'] != dist_flat['TimeSeries2']]
    # Sort by distance (smallest distance = most similar)
    dist_flat_sorted = dist_flat.sort_values(by='Distance')
    # Remove duplicate pairs (order doesn't matter)
    dist_flat_sorted['SortedPair'] = dist_flat_sorted.apply(lambda x: tuple(sorted([x['TimeSeries1'], x['TimeSeries2']])), axis=1)
    dist_flat_sorted = dist_flat_sorted.drop_duplicates(subset='SortedPair').drop(columns=['SortedPair'])
        
    # Save the sorted pairs to a CSV file
    return {"dtw_matrix": dist_matrix_df, "dtw_pairs": dist_flat_sorted}


import pandas as pd
import plotly.express as px
import os

def plot_most_similar_dtw(dtw_pairs: pd.DataFrame, stock_data: pd.DataFrame, num_to_plot: int,    output_path: str, annotations=None, important_dates=None, highlight_periods=None, filtering=''):
    pass
    """
    Plot and save the top most similar time series (based on precomputed DTW) from stock data.

    Args:
        dtw_pairs (pd.DataFrame): DataFrame containing precomputed DTW distances with columns ['TimeSeries1', 'TimeSeries2', 'Distance'].
        stock_data (pd.DataFrame): DataFrame where columns are tickers and rows are closing prices over time.
        num_to_plot (int): Number of most similar time series to plot.
        output_path (str): Path to save the plot.
        annotations (list, optional): List of dicts for custom annotations.
        important_dates (list, optional): List of dates to highlight as vertical lines.
        highlight_periods (list, optional): List of date ranges to highlight.
        filtering (str, optional): Type of filtering ('ma' for moving average, 'ema' for exponential moving average).
    """
    """ stock_data.drop(index=stock_data.index[0], axis=0, inplace=True)

    # Remove rows where the DTW distance is 0
    dtw_pairs = dtw_pairs[dtw_pairs['Distance'] > 0]

    # Filter out pairs where TimeSeries1 and TimeSeries2 are the same stock
    dtw_pairs_filtered = dtw_pairs[dtw_pairs['TimeSeries1'].str.split('.').str[0] != dtw_pairs['TimeSeries2'].str.split('.').str[0]]
    # Sort by DTW distance and select the top num_to_plot pairs
    dtw_pairs_sorted = dtw_pairs_filtered.sort_values(by='Distance').head(num_to_plot)

    # Get the unique tickers from the selected pairs
    selected_tickers = set(dtw_pairs_sorted['TimeSeries1']).union(set(dtw_pairs_sorted['TimeSeries2']))
    print(f"Selected time series: {selected_tickers}")

    if not selected_tickers:
        print("No time series selected for plotting.")
        return

    # Convert 'Date' column to datetime
    stock_data['Date'] = pd.to_datetime(stock_data['Date'])

    # Prepare data for plotting
    plot_data = []
    for ticker in selected_tickers:
        df = stock_data[['Date', ticker]].rename(columns={ticker: 'Value'})

        # Apply filtering if specified
        if filtering == 'ma':
            df['Value'] = df['Value'].rolling(window=30, min_periods=1, center=True).mean()
        elif filtering == 'ema':
            df['Value'] = df['Value'].ewm(span=30, adjust=False).mean()

        df.dropna(subset=['Date', 'Value'], inplace=True)
        df['TimeSeries'] = ticker  # Label each time series
        plot_data.append(df)

    # Combine all series into a single DataFrame
    plot_df = pd.concat(plot_data, ignore_index=True)

    # Plot all the selected time series
    fig = px.line(
        plot_df,
        x='Date',
        y='Value',
        color='TimeSeries',
        title='Most Similar Time Series Based on DTW'
    )

    # Add custom annotations
    if annotations:
        for annotation in annotations:
            fig.add_annotation(
                x=annotation['x'], 
                yref='paper',
                y=1.05,
                text=annotation['text'],
                showarrow=False
            )

    # Add vertical lines for important dates
    if important_dates:
        for date in pd.to_datetime(important_dates):
            fig.add_vline(x=date, line_color="red", line_dash="dash", annotation_text="Event")

    # Highlight specific periods
    if highlight_periods:
        for period in highlight_periods:
            fig.add_vrect(
                x0=pd.to_datetime(period[0]), 
                x1=pd.to_datetime(period[1]),
                fillcolor="LightGray", 
                opacity=0.3,
                layer="below", 
                line_width=0
            )

    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=False)
    )

    # Ensure the directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save plot as an interactive HTML file
    fig.write_html(output_path)
    print(f"Plot saved at {output_path}") """




import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import os

def plot_most_similar_dtw(dtw_pairs: pd.DataFrame, stock_data: pd.DataFrame, num_to_plot: int, 
                          output_path: str, annotations=None, important_dates=None, 
                          highlight_periods=None, filtering=''):
    """
    Plot and save the top most similar time series (based on precomputed DTW) from stock data.
    """
    # Clean up stock data and remove the first row if necessary
    stock_data.drop(index=stock_data.index[0], axis=0, inplace=True)

    # Filter out self-pairs and sort DTW distances
    dtw_pairs = dtw_pairs[dtw_pairs['Distance'] > 0]
    dtw_pairs_filtered = dtw_pairs[dtw_pairs['TimeSeries1'].str.split('.').str[0] != dtw_pairs['TimeSeries2'].str.split('.').str[0]]
    dtw_pairs_sorted = dtw_pairs_filtered.sort_values(by='Distance').head(num_to_plot)

    # Get the unique tickers from the most similar pairs
    selected_tickers = set(dtw_pairs_sorted['TimeSeries1']).union(set(dtw_pairs_sorted['TimeSeries2']))
    print(f"Selected time series: {selected_tickers}")

    if not selected_tickers:
        print("No time series selected for plotting.")
        return

    # Convert 'Date' column to datetime
    stock_data['Date'] = pd.to_datetime(stock_data['Date'])

    # Prepare data for plotting, including filtering if specified
    plot_data = []
    for ticker in selected_tickers:
        df = stock_data[['Date', ticker]].rename(columns={ticker: 'Value'})
        
        if filtering == 'ma':
            df['Value'] = df['Value'].rolling(window=30, min_periods=1, center=True).mean()
        elif filtering == 'ema':
            df['Value'] = df['Value'].ewm(span=30, adjust=False).mean()
        
        df.dropna(subset=['Date', 'Value'], inplace=True)
        df['TimeSeries'] = ticker
        plot_data.append(df)

    # Combine all series into a single DataFrame
    plot_df = pd.concat(plot_data, ignore_index=True)

    # Create subplots for each pair of most similar time series
    fig = make_subplots(
        rows=num_to_plot, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        subplot_titles=[f"Pair {i+1}: {row['TimeSeries1']} vs {row['TimeSeries2']}" for i, row in dtw_pairs_sorted.iterrows()]
    )

    for i, row in dtw_pairs_sorted.iterrows():
        ts1 = row['TimeSeries1']
        ts2 = row['TimeSeries2']
        df1 = stock_data[['Date', ts1]].rename(columns={ts1: 'Value'})
        df2 = stock_data[['Date', ts2]].rename(columns={ts2: 'Value'})

        # Apply filtering
        if filtering == 'ma':
            df1['Value'] = df1['Value'].rolling(window=30, min_periods=1, center=True).mean()
            df2['Value'] = df2['Value'].rolling(window=30, min_periods=1, center=True).mean()
        elif filtering == 'ema':
            df1['Value'] = df1['Value'].ewm(span=30, adjust=False).mean()
            df2['Value'] = df2['Value'].ewm(span=30, adjust=False).mean()

        df1.dropna(subset=['Date', 'Value'], inplace=True)
        df2.dropna(subset=['Date', 'Value'], inplace=True)

        # Add lines to subplot
        fig.add_trace(go.Scatter(x=df1['Date'], y=df1['Value'], mode='lines', name=ts1), row=i+1, col=1)
        fig.add_trace(go.Scatter(x=df2['Date'], y=df2['Value'], mode='lines', name=ts2), row=i+1, col=1)

    # Add custom annotations, important dates, and highlight periods if provided
    if annotations:
        for annotation in annotations:
            fig.add_annotation(x=annotation['x'], yref='paper', y=1.05, text=annotation['text'], showarrow=False)

    if important_dates:
        for date in pd.to_datetime(important_dates):
            fig.add_vline(x=date, line_color="red", line_dash="dash", annotation_text="Event")

    if highlight_periods:
        for period in highlight_periods:
            fig.add_vrect(x0=pd.to_datetime(period[0]), x1=pd.to_datetime(period[1]),
                          fillcolor="LightGray", opacity=0.3, layer="below", line_width=0)

    # Finalize plot layout
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=False),
        title='Most Similar Time Series Based on DTW'
    )

    # Ensure the directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save the plot as an interactive HTML file
    fig.write_html(output_path)
    print(f"Plot saved at {output_path}")
