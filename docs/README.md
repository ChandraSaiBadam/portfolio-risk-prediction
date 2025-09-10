# Portfolio Risk Prediction Web Application

## Overview

This web application predicts portfolio risk using historical stock market data. It incorporates data collection, feature engineering, risk calculation (VaR), volatility forecasting with machine learning, and interactive visualizations.

## Features

- **Data Collection**: Fetches daily historical stock prices from Yahoo Finance for selected stocks.
- **Data Preprocessing**: Cleans data, handles missing values, computes daily returns.
- **Feature Engineering**: Calculates technical indicators (MA, RSI, MACD) and portfolio metrics.
- **Risk Calculation**: Computes Value-at-Risk (VaR) using Historical Simulation and Variance-Covariance methods at 95% and 99% confidence levels.
- **Volatility Forecasting**: Uses Random Forest regression to predict next 7 days' volatility.
- **Model Evaluation**: Provides RMSE/MAE for predictions and backtests VaR.
- **Web Interface**: Streamlit-based UI for user interaction.
- **Visualizations**: Interactive charts for price trends, volatility, and VaR backtesting.
- **Download**: Export results as CSV.

## Project Structure

```
finance project/
├── app/
│   └── app.py                 # Main Streamlit application
├── data/
│   ├── [ticker].csv           # Raw data files
│   └── cleaned/
│       └── [ticker]_cleaned.csv  # Processed data
├── docs/
│   └── README.md              # This documentation
├── models/
│   └── [ticker]_volatility_model.pkl  # Trained ML models
├── scripts/
│   ├── data_collection.py     # Data fetching script
│   ├── data_preprocessing.py  # Data cleaning script
│   ├── feature_engineering.py # Feature calculation module
│   ├── risk_calculation.py    # VaR calculation module
│   ├── model_training.py      # ML model training
│   └── train_models.py        # Script to train all models
├── Dockerfile                 # Docker configuration
├── requirements.txt           # Python dependencies
└── README.md                  # Project README
```

## Installation and Setup

### Prerequisites

- Python 3.9+
- pip

### Local Installation

1. Clone or download the project.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run data collection:
   ```
   python scripts/data_collection.py
   ```
4. Preprocess data:
   ```
   python scripts/data_preprocessing.py
   ```
5. Train models:
   ```
   python scripts/train_models.py
   ```
6. Run the application:
   ```
   streamlit run app/app.py
   ```

## Usage

1. Open the Streamlit app in your browser.
2. Select stocks from the sidebar.
3. Adjust portfolio weights using sliders.
4. Choose VaR confidence levels and forecast horizon.
5. Click "Run Prediction" to compute and display results.
6. View metrics, charts, and download data.

## Data Collection

- **Source**: Yahoo Finance via yfinance library.
- **Stocks**: AAPL, MSFT, TSLA, AMZN, GOOGL.
- **Period**: 2022-01-01 to 2024-01-01.
- **Data**: Date, Open, High, Low, Close, Volume.

## Risk Calculation

- **VaR Methods**:
  - Historical Simulation: Sorts historical returns and finds the (1-confidence) percentile.
  - Variance-Covariance: Assumes normal distribution, VaR = - (mean + z \* std).
- **Confidence Levels**: 95% and 99%.

## Model Training

- **Algorithm**: Random Forest Regressor.
- **Features**: MA10, MA30, RSI, MACD components, lagged returns, rolling volatility.
- **Target**: Next day's absolute return (proxy for volatility).
- **Evaluation**: RMSE and MAE on test set.

## Deployment

### Docker

1. Build the image:
   ```
   docker build -t portfolio-risk .
   ```
2. Run the container:
   ```
   docker run -p 8501:8501 portfolio-risk
   ```

### Streamlit Cloud

1. Upload the project to GitHub.
2. Connect to Streamlit Cloud.
3. Deploy `app/app.py` with `requirements.txt`.

## Mobile and Desktop Responsiveness

The Streamlit app is responsive and works on both mobile and desktop devices.

## Contributing

Feel free to contribute by improving models, adding features, or fixing bugs.

## License

This project is open-source. Use at your own risk.
