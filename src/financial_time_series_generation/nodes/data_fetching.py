
import yfinance as yf
import pandas as pd

def fetch_stock_data(file_path: str, sheet_name: str) -> pd.DataFrame:
    """
    Reads tickers from a specific sheet in an Excel file, fetches stock data (date and close price) from Yahoo Finance in batches.

    Args:
        file_path: Path to the Excel file containing the stock tickers.
        sheet_name: The sheet name or index to read the tickers from.

    Returns:
        A consolidated DataFrame containing stock data for all tickers.
    """
    batch_size = 1000
    period = '10y'
    # Step 1: Read tickers from the specified sheet in the Excel file
    tickers_df = pd.read_excel(file_path, sheet_name=sheet_name, engine='openpyxl')
    
    # Convert tickers to string and drop NaN values
    tickers = tickers_df['Ticker'].astype(str).dropna().tolist()

    # Initialize a list to store fetched data
    all_data = []

    # Step 2: Fetch data in batches
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        print(f"Processing batch {i // batch_size + 1}: {len(batch)} tickers.")
        
        for ticker in batch:
            try:
                # Fetch stock data
                data = yf.download(ticker, period=period, auto_adjust=False)
                if data.empty:
                    print(f"No data found for ticker {ticker}.")
                    continue
                # Reset index to make 'Date' a column
                data.reset_index(inplace=True)
                # Rename 'Close' column to the ticker name
                data = data[['Date', 'Close']].rename(columns={'Close': ticker})
                all_data.append(data)
            except Exception as e:
                print(f"Error downloading data for {ticker}: {e}")
                continue

    # Step 3: Concatenate all DataFrames along the columns (axis=1)
    if all_data:
        # Merge all stock data on 'Date' column
        result = all_data[0]
        for df in all_data[1:]:
            result = pd.merge(result, df, on='Date', how='outer')
        return result
    else:
        print("No data was fetched.")
        return pd.DataFrame()  # Return an empty DataFrame if no data was fetched




