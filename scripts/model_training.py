from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import pandas as pd
import numpy as np
import os
from scripts.feature_engineering import prepare_features_for_model

def train_volatility_model(ticker):
    df = prepare_features_for_model(ticker)

    # Target: next day's absolute return as proxy for volatility
    df['Target'] = df['Returns'].shift(-1).abs()
    df = df.dropna()

    features = ['MA10', 'MA30', 'RSI', 'MACD', 'MACD_hist', 'MACD_signal', 'Lag1_Return', 'Lag2_Return', 'Volatility_10']
    X = df[features]
    y = df['Target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print(f'Model for {ticker}: RMSE: {rmse:.4f}, MAE: {mae:.4f}')

    # Save model
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_root, 'models', f'{ticker}_volatility_model.pkl')
    joblib.dump(model, model_path)

    return model

def forecast_volatility(ticker, days=7):
    # Load model
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_root, 'models', f'{ticker}_volatility_model.pkl')

    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        return 0.0  # Return 0 if model not found

    # Load latest data
    df = prepare_features_for_model(ticker)
    latest = df.iloc[-1][['MA10', 'MA30', 'RSI', 'MACD', 'MACD_hist', 'MACD_signal', 'Lag1_Return', 'Lag2_Return', 'Volatility_10']].values.reshape(1, -1)

    # For simplicity, predict the next day's volatility
    prediction = model.predict(latest)[0]

    # For multiple days, repeat or use a loop, but for now return the prediction
    return prediction