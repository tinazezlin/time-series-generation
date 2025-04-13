
import pandas as pd
import ast



def fill_missing_for_each_ticker(data: pd.DataFrame) -> pd.DataFrame:
    """
    Fills the missing values for each ticker in the data.
    Leaves initial NaN values until the first valid value is encountered, then forward fills.
    Ensures the data is in numeric format (float).
    """
    tickers = data.columns.drop('Date')  # Exclude the 'Date' column
    
    for ticker in tickers:
        ticker_data = data[ticker]
        
        # Ensure the data is treated as numeric (coerce non-numeric to NaN)
        ticker_data = pd.to_numeric(ticker_data, errors='coerce')
        
        # Find the index of the first valid value
        first_valid_idx = ticker_data.first_valid_index()
        
        if first_valid_idx is not None:
            # Keep initial NaNs and forward fill from the first valid value onwards
            data[ticker] = pd.concat([ticker_data[:first_valid_idx], ticker_data[first_valid_idx:].ffill()])
        
    return data

def slice_data(data: pd.DataFrame, window_size: int) -> pd.DataFrame:
    """
    Slices the stock data into non-overlapping sequences of length `window_size`.

    Args:
        data (pd.DataFrame): Stock data with 'Date' as a column and tickers as other columns.
        window_size (int): Length of each disjoint slice.

    Returns:
        pd.DataFrame: A new DataFrame with arrays of close prices in each cell.
    """
    data.drop(index=data.index[0], axis=0, inplace=True)
    
    # Fill missing values for each ticker using the custom function
    data = fill_missing_for_each_ticker(data)

    # Exclude 'Date' column to operate on tickers only
    tickers = data.columns.drop('Date')
    
    # Create an empty list to store sliced rows
    sliced_rows = []
    
    # Iterate over disjoint slices
    for i in range(0, len(data), window_size):
        # Get the slice (ensure it is full-length)
        sliced_data = data.iloc[i:i + window_size]
        if len(sliced_data) < window_size:  # Skip incomplete slices
            continue
        
        # Prepare the row with date and arrays for each ticker
        row = {'Date': sliced_data['Date'].iloc[-1],# Take the last date of the slice
               'Date_Sequence': sliced_data['Date'].tolist()}  
        for ticker in tickers:
            row[ticker] = sliced_data[ticker].tolist()  # Create a list of values for each ticker
        
        sliced_rows.append(row)

    
    # Convert to DataFrame
    return pd.DataFrame(sliced_rows)

#======================= CONVERT TO DICT ============================================================

def dataframe_to_dict(df: pd.DataFrame) -> dict:
    """
    Convert a DataFrame to a dictionary where keys are column names and values are nested lists of sequences.

    Args:
        df (pd.DataFrame): The input DataFrame.

    Returns:
        dict: Dictionary where keys are column names, and values are nested lists of sequences.
    """
    df = df.drop(columns=['Date', 'Date_Sequence'], errors='ignore')  # Drop unnecessary columns if they exist
    data_dict = {}

    for column in df.columns:
        data = df[column].dropna().astype(str)  # Convert to string to avoid NaN issues

        # Convert string representations of lists into actual lists safely
        processed_data = []
        for item in data:
            try:
                sequence = ast.literal_eval(item)  # Use safe parsing
                processed_data.append([sequence])  # Wrap each sequence in an additional list
            except (SyntaxError, ValueError):
                processed_data.append([[]])  # Handle corrupted values safely

        data_dict[column] = processed_data  # Store processed sequences

    return data_dict


