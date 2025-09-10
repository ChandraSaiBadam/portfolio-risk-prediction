import yfinance as yf
import pandas as pd
import os

# List of stock tickers
tickers = ['AAPL', 'MSFT', 'TSLA', 'AMZN', 'GOOGL']

# Date range for historical data
start_date = '2022-01-01'
end_date = '2024-01-01'

# Data directory
data_dir = 'data'
os.makedirs(data_dir, exist_ok=True)

# Fetch and save data for each ticker
for ticker in tickers:
    print(f'Fetching data for {ticker}...')
    data = yf.download(ticker, start=start_date, end=end_date)
    data.to_csv(f'{data_dir}/{ticker}.csv')
    print(f'Data for {ticker} saved to {data_dir}/{ticker}.csv')