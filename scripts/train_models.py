from model_training import train_volatility_model

tickers = ['AAPL', 'MSFT', 'TSLA', 'AMZN', 'GOOGL']

for ticker in tickers:
    print(f'Training model for {ticker}...')
    train_volatility_model(ticker)
    print(f'Model for {ticker} trained and saved.')