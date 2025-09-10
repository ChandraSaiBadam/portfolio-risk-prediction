import pandas as pd
import numpy as np
import os

def load_cleaned_data(ticker):
    # Get the project root directory
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(project_root, 'data', 'cleaned', f'{ticker}_cleaned.csv')
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    return df

def add_technical_indicators(df):
    # Moving Averages
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA30'] = df['Close'].rolling(window=30).mean()

    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_hist'] = df['MACD'] - df['MACD_signal']

    return df

def compute_portfolio_metrics(tickers, weights):
    returns_list = []
    for ticker in tickers:
        df = load_cleaned_data(ticker)
        returns_list.append(df['Returns'])

    portfolio_df = pd.concat(returns_list, axis=1, keys=tickers)
    portfolio_df['Portfolio_Return'] = portfolio_df.dot(weights)
    portfolio_df['Portfolio_Volatility'] = portfolio_df[tickers].std(axis=1)

    return portfolio_df

def prepare_features_for_model(ticker):
    df = load_cleaned_data(ticker)
    df = add_technical_indicators(df)
    # Add more features if needed, like lagged returns, etc.
    df['Lag1_Return'] = df['Returns'].shift(1)
    df['Lag2_Return'] = df['Returns'].shift(2)
    df['Volatility_10'] = df['Returns'].rolling(10).std()
    df = df.dropna()
    return df