import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys
import os

# Add the parent directory to the path so we can import from scripts
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.feature_engineering import load_cleaned_data, compute_portfolio_metrics
from scripts.risk_calculation import calculate_var, backtest_var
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
    try:
        if not selected_tickers:
            st.error("Please select at least one stock.")
        elif sum(weights) == 0:
            st.error("Please assign non-zero weights to selected stocks.")
        else:
            # Compute portfolio metrics
            portfolio_df = compute_portfolio_metrics(selected_tickers, weights)
            returns = portfolio_df['Portfolio_Return'].dropna().values

            if len(returns) < 30:
                st.error("Insufficient data for reliable risk calculations. Need at least 30 trading days.")
            else:
                st.header("Portfolio Risk Metrics")

                # Portfolio Summary Statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    avg_return = np.mean(returns) * 252  # Annualized
                    st.metric("Annualized Return", f"{avg_return:.2%}")
                with col2:
                    volatility = np.std(returns) * np.sqrt(252)  # Annualized
                    st.metric("Annualized Volatility", f"{volatility:.2%}")
                with col3:
                    sharpe = portfolio_df['Sharpe_Ratio'].iloc[-1] * np.sqrt(252) if 'Sharpe_Ratio' in portfolio_df.columns else 0
                    st.metric("Sharpe Ratio", f"{sharpe:.2f}")

                # VaR Calculations
                var_results = {}
                for conf in confidence_levels:
                    try:
                        var_hist = calculate_var(returns, conf, 'historical')
                        var_vc = calculate_var(returns, conf, 'variance_covariance')
                        var_results[conf] = {'Historical': var_hist, 'Variance-Covariance': var_vc}
                    except Exception as e:
                        st.warning(f"Error calculating VaR for {int(conf*100)}% confidence: {e}")
                        var_results[conf] = {'Historical': 0.0, 'Variance-Covariance': 0.0}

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
                valid_forecasts = 0

                for i, ticker in enumerate(selected_tickers):
                    try:
                        pred = forecast_volatility(ticker, horizon)
                        if not np.isnan(pred) and pred >= 0:
                            weight_contrib = pred * weights[i]
                            forecasts.append(weight_contrib)
                            valid_forecasts += 1
                        else:
                            forecasts.append(0.0)
                    except Exception as e:
                        st.warning(f"Could not forecast volatility for {ticker}: {e}")
                        forecasts.append(0.0)

                if valid_forecasts > 0:
                    total_forecast = sum(forecasts)
                    avg_forecast = total_forecast / valid_forecasts if valid_forecasts > 0 else 0
                    st.metric(f"Average Forecasted Volatility (next {horizon} days)", f"{avg_forecast:.4f}")
                else:
                    st.warning("Could not generate volatility forecasts. Please ensure models are trained.")

                # Visualizations
                st.header("Visualizations")

                # Portfolio Cumulative Returns
                portfolio_df['Cumulative_Return'] = (1 + portfolio_df['Portfolio_Return']).cumprod()
                fig1 = go.Figure()
                fig1.add_trace(go.Scatter(x=portfolio_df.index, y=portfolio_df['Cumulative_Return'],
                                        mode='lines', name='Cumulative Return'))
                fig1.update_layout(title="Portfolio Cumulative Returns",
                                 xaxis_title="Date", yaxis_title="Cumulative Return")
                st.plotly_chart(fig1)

                # Rolling Volatility
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=portfolio_df.index, y=portfolio_df['Portfolio_Volatility'],
                                        mode='lines', name='Rolling Volatility'))
                fig2.update_layout(title="Rolling Portfolio Volatility (30-day)",
                                 xaxis_title="Date", yaxis_title="Volatility")
                st.plotly_chart(fig2)

                # Sharpe Ratio over time
                if 'Sharpe_Ratio' in portfolio_df.columns:
                    fig3 = go.Figure()
                    fig3.add_trace(go.Scatter(x=portfolio_df.index, y=portfolio_df['Sharpe_Ratio'],
                                            mode='lines', name='Sharpe Ratio'))
                    fig3.update_layout(title="Rolling Sharpe Ratio (30-day)",
                                     xaxis_title="Date", yaxis_title="Sharpe Ratio")
                    st.plotly_chart(fig3)

                # VaR Backtesting
                st.header("VaR Backtesting Results")

                # Calculate rolling VaR for backtesting
                rolling_window = 252  # One year of trading days
                backtest_results = {}

                for conf in confidence_levels:
                    var_hist_series = []
                    var_vc_series = []

                    for i in range(rolling_window, len(returns)):
                        window_returns = returns[i-rolling_window:i]
                        try:
                            var_h = calculate_var(window_returns, conf, 'historical')
                            var_v = calculate_var(window_returns, conf, 'variance_covariance')
                            var_hist_series.append(var_h)
                            var_vc_series.append(var_v)
                        except:
                            var_hist_series.append(0)
                            var_vc_series.append(0)

                    # Backtest the VaR predictions
                    test_returns = returns[rolling_window:]
                    if len(var_hist_series) == len(test_returns):
                        backtest_hist = backtest_var(test_returns, np.array(var_hist_series), conf)
                        backtest_vc = backtest_var(test_returns, np.array(var_vc_series), conf)
                        backtest_results[conf] = {'Historical': backtest_hist, 'Variance-Covariance': backtest_vc}

                # Display backtesting results
                for conf, methods in backtest_results.items():
                    st.subheader(f"VaR Backtesting at {int(conf*100)}% Confidence")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**Historical Simulation**")
                        hist_results = methods['Historical']
                        st.metric("Hit Rate", f"{hist_results['hit_rate']:.1%}")
                        st.metric("Expected Hit Rate", f"{hist_results['expected_hit_rate']:.1%}")
                        st.metric("Kupiec Test p-value", f"{hist_results['p_value']:.3f}")
                        if hist_results['model_acceptance']:
                            st.success("Model Accepted (p > 0.05)")
                        else:
                            st.warning("Model Rejected (p ≤ 0.05)")

                    with col2:
                        st.markdown("**Variance-Covariance**")
                        vc_results = methods['Variance-Covariance']
                        st.metric("Hit Rate", f"{vc_results['hit_rate']:.1%}")
                        st.metric("Expected Hit Rate", f"{vc_results['expected_hit_rate']:.1%}")
                        st.metric("Kupiec Test p-value", f"{vc_results['p_value']:.3f}")
                        if vc_results['model_acceptance']:
                            st.success("Model Accepted (p > 0.05)")
                        else:
                            st.warning("Model Rejected (p ≤ 0.05)")

                # Download option
                st.header("Download Results")
                csv = portfolio_df.to_csv()
                st.download_button("Download Portfolio Data as CSV", csv, "portfolio_data.csv", "text/csv")

    except Exception as e:
        st.error(f"An error occurred during calculation: {e}")
        st.info("Please check your inputs and try again.")

st.sidebar.markdown("---")
st.sidebar.markdown("**Instructions:** Select stocks, adjust weights, choose confidence levels and horizon, then click 'Run Prediction' to see results.")