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
    """Add technical indicators with proper calculations and error handling."""

    # Moving Averages
    df['MA10'] = df['Close'].rolling(window=10, min_periods=1).mean()
    df['MA30'] = df['Close'].rolling(window=30, min_periods=1).mean()

    # RSI - Correct implementation using exponential moving averages
    delta = df['Close'].diff()

    # Calculate gains and losses
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    # Use exponential moving averages for RSI calculation
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=1).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=1).mean()

    # Avoid division by zero
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df['RSI'] = 100 - (100 / (1 + rs))

    # Fill NaN values in RSI with 50 (neutral)
    df['RSI'] = df['RSI'].fillna(50)

    # MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_hist'] = df['MACD'] - df['MACD_signal']

    return df

def compute_portfolio_metrics(tickers, weights):
    """
    Compute portfolio metrics with proper error handling and validation.
    """
    if not tickers:
        raise ValueError("No tickers provided")

    if len(weights) != len(tickers):
        raise ValueError("Number of weights must match number of tickers")

    # Normalize weights to ensure they sum to 1
    weights = np.array(weights)
    if weights.sum() == 0:
        raise ValueError("Weights cannot all be zero")

    weights = weights / weights.sum()

    returns_list = []
    data_frames = []

    for ticker in tickers:
        try:
            df = load_cleaned_data(ticker)
            if df.empty or 'Returns' not in df.columns:
                raise ValueError(f"Invalid data for {ticker}")
            returns_list.append(df['Returns'])
            data_frames.append(df)
        except Exception as e:
            raise ValueError(f"Error loading data for {ticker}: {e}")

    # Create portfolio DataFrame
    portfolio_df = pd.concat(returns_list, axis=1, keys=tickers)

    # Calculate portfolio returns (weighted average)
    portfolio_df['Portfolio_Return'] = portfolio_df.dot(weights)

    # Calculate portfolio volatility (standard deviation of portfolio returns)
    portfolio_df['Portfolio_Volatility'] = portfolio_df['Portfolio_Return'].rolling(window=30, min_periods=1).std()

    # Calculate Sharpe ratio (assuming risk-free rate of 0.02 or 2%)
    risk_free_rate = 0.02 / 252  # Daily risk-free rate
    excess_returns = portfolio_df['Portfolio_Return'] - risk_free_rate
    portfolio_df['Sharpe_Ratio'] = excess_returns.rolling(window=30, min_periods=1).mean() / portfolio_df['Portfolio_Volatility']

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