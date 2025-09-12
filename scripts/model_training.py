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
    """
    Forecast volatility for a given ticker with proper error handling.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_root, 'models', f'{ticker}_volatility_model.pkl')

    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print(f"Model not found for {ticker}")
        return 0.0
    except Exception as e:
        print(f"Error loading model for {ticker}: {e}")
        return 0.0

    try:
        # Load latest data
        df = prepare_features_for_model(ticker)

        if df.empty or len(df) < 30:
            print(f"Insufficient data for {ticker}")
            return 0.0

        # Get latest features
        feature_cols = ['MA10', 'MA30', 'RSI', 'MACD', 'MACD_hist', 'MACD_signal', 'Lag1_Return', 'Lag2_Return', 'Volatility_10']
        latest_data = df.iloc[-1][feature_cols]

        # Check for NaN values
        if latest_data.isnull().any():
            print(f"Missing data in features for {ticker}")
            return 0.0

        latest = latest_data.values.reshape(1, -1)

        # Make prediction
        prediction = model.predict(latest)[0]

        # Validate prediction
        if np.isnan(prediction) or prediction < 0:
            print(f"Invalid prediction for {ticker}: {prediction}")
            return 0.0

        # For multiple days, we could implement a more sophisticated approach
        # For now, return the single-day prediction
        return float(prediction)

    except Exception as e:
        print(f"Error forecasting volatility for {ticker}: {e}")
        return 0.0