import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys
import os

# Add the parent directory to the path so we can import from scripts
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.feature_engineering import load_cleaned_data, compute_portfolio_metrics
from scripts.risk_calculation import calculate_var
from scripts.model_training import forecast_volatility

st.title("Portfolio Risk Prediction Web Application")

st.sidebar.header("Portfolio Configuration")

tickers = ['AAPL', 'MSFT', 'TSLA', 'AMZN', 'GOOGL']
selected_tickers = st.sidebar.multiselect("Select Stocks", tickers, default=tickers[:3])

weights = []
for ticker in selected_tickers:
    weight = st.sidebar.slider(f"Weight for {ticker}", 0.0, 1.0, 1.0 / len(selected_tickers))
    weights.append(weight)

weights = np.array(weights)
if weights.sum() > 0:
    weights = weights / weights.sum()

confidence_levels = st.sidebar.multiselect("VaR Confidence Levels", [0.95, 0.99], default=[0.95])
horizon = st.sidebar.selectbox("Forecast Horizon (days)", [1, 7, 14, 30], index=1)

if st.sidebar.button("Run Prediction"):
    if not selected_tickers:
        st.error("Please select at least one stock.")
    else:
        # Compute portfolio metrics
        portfolio_df = compute_portfolio_metrics(selected_tickers, weights)
        returns = portfolio_df['Portfolio_Return'].dropna().values

        st.header("Portfolio Risk Metrics")

        var_results = {}
        for conf in confidence_levels:
            var_hist = calculate_var(returns, conf, 'historical')
            var_vc = calculate_var(returns, conf, 'variance_covariance')
            var_results[conf] = {'Historical': var_hist, 'Variance-Covariance': var_vc}

        for conf, methods in var_results.items():
            st.subheader(f"VaR at {int(conf*100)}% Confidence")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Historical Simulation", f"{methods['Historical']:.4f}")
            with col2:
                st.metric("Variance-Covariance", f"{methods['Variance-Covariance']:.4f}")

        # Forecasted Volatility
        st.header("Forecasted Volatility")
        forecasts = []
        for ticker in selected_tickers:
            try:
                pred = forecast_volatility(ticker, horizon)
                forecasts.append(pred * weights[selected_tickers.index(ticker)])
            except FileNotFoundError:
                st.warning(f"Model for {ticker} not found. Please train the models first.")
                forecasts.append(0)

        if forecasts:
            total_forecast = sum(forecasts)
            st.metric(f"Average Forecasted Volatility (next {horizon} days)", f"{total_forecast:.4f}")

        # Visualizations
        st.header("Visualizations")

        # Portfolio Cumulative Returns
        portfolio_df['Cumulative_Return'] = (1 + portfolio_df['Portfolio_Return']).cumprod()
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=portfolio_df.index, y=portfolio_df['Cumulative_Return'], mode='lines', name='Cumulative Return'))
        fig1.update_layout(title="Portfolio Cumulative Returns", xaxis_title="Date", yaxis_title="Cumulative Return")
        st.plotly_chart(fig1)

        # Rolling Volatility
        portfolio_df['Rolling_Volatility'] = portfolio_df['Portfolio_Return'].rolling(30).std()
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=portfolio_df.index, y=portfolio_df['Rolling_Volatility'], mode='lines', name='Rolling Volatility'))
        fig2.update_layout(title="Rolling Volatility (30-day)", xaxis_title="Date", yaxis_title="Volatility")
        st.plotly_chart(fig2)

        # Download option
        st.header("Download Results")
        csv = portfolio_df.to_csv()
        st.download_button("Download Portfolio Data as CSV", csv, "portfolio_data.csv", "text/csv")

st.sidebar.markdown("---")
st.sidebar.markdown("**Instructions:** Select stocks, adjust weights, choose confidence levels and horizon, then click 'Run Prediction' to see results.")