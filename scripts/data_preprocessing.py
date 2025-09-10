import pandas as pd
import numpy as np
import os

# Directories
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(project_root, 'data')
cleaned_dir = os.path.join(data_dir, 'cleaned')
os.makedirs(cleaned_dir, exist_ok=True)

# List of tickers
tickers = ['AAPL', 'MSFT', 'TSLA', 'AMZN', 'GOOGL']

# Process each ticker
for ticker in tickers:
    file_path = os.path.join(data_dir, f'{ticker}.csv')
    df = pd.read_csv(file_path, skiprows=3, index_col=0, parse_dates=True, names=['Date', 'Close', 'High', 'Low', 'Open', 'Volume'])

    # Ensure Date is datetime
    df.index = pd.to_datetime(df.index)

    # Handle missing values (forward fill)
    df = df.fillna(method='ffill')

    # Compute daily returns
    df['Returns'] = np.log(df['Close'] / df['Close'].shift(1))

    # Drop NaN values from returns
    df = df.dropna()

    # Save cleaned data
    df.to_csv(os.path.join(cleaned_dir, f'{ticker}_cleaned.csv'))
    print(f'Cleaned data for {ticker} saved to {cleaned_dir}/{ticker}_cleaned.csv')