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
                # Educational Introduction
                st.header("📊 Portfolio Risk Analysis Results")

                with st.expander("ℹ️ Understanding Your Portfolio Risk Metrics", expanded=False):
                    st.markdown("""
                    **What you're seeing here:**
                    - **Annualized Return**: Your portfolio's expected yearly return based on historical data
                    - **Annualized Volatility**: How much your portfolio typically fluctuates in a year
                    - **Sharpe Ratio**: Risk-adjusted return measure (higher is better)
                    - **VaR (Value at Risk)**: Maximum potential loss over a specific time period
                    - **Volatility Forecast**: Predicted price fluctuation for the next few days
                    """)

                # Portfolio Summary Statistics
                st.subheader("📈 Portfolio Performance Summary")
                col1, col2, col3 = st.columns(3)

                with col1:
                    avg_return = np.mean(returns) * 252  # Annualized
                    st.metric("Annualized Return",
                             f"{avg_return:.2%}",
                             help="Expected yearly return based on historical performance. Calculated as average daily return × 252 trading days.")
                with col2:
                    volatility = np.std(returns) * np.sqrt(252)  # Annualized
                    st.metric("Annualized Volatility",
                             f"{volatility:.2%}",
                             help="Portfolio's typical yearly fluctuation. Higher values indicate more risk and potential returns.")
                with col3:
                    sharpe = portfolio_df['Sharpe_Ratio'].iloc[-1] * np.sqrt(252) if 'Sharpe_Ratio' in portfolio_df.columns else 0
                    st.metric("Sharpe Ratio",
                             f"{sharpe:.2f}",
                             help="Risk-adjusted return. Values >1 are good, >2 are excellent. Measures excess return per unit of risk.")

                # VaR Calculations
                st.subheader("🎯 Value at Risk (VaR) Analysis")

                with st.expander("ℹ️ What is VaR?", expanded=False):
                    st.markdown("""
                    **Value at Risk (VaR)** tells you the maximum amount you could lose on your portfolio over a specific time period with a given confidence level.

                    **Example**: A 95% VaR of 3.2% means there's a 5% chance your portfolio could lose MORE than 3.2% in a day.

                    **Two Calculation Methods:**
                    - **Historical Simulation**: Uses actual past returns to estimate risk
                    - **Variance-Covariance**: Assumes returns follow a normal distribution
                    """)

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
                    st.markdown(f"#### VaR at {int(conf*100)}% Confidence Level")
                    st.markdown(f"*This means {int(conf*100)}% confidence that losses WON'T exceed these amounts*")

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Historical Simulation",
                                 f"{methods['Historical']:.2%}",
                                 help=f"Based on actual historical returns. {int(conf*100)}% chance of losing LESS than this amount.")
                    with col2:
                        st.metric("Variance-Covariance",
                                 f"{methods['Variance-Covariance']:.2%}",
                                 help=f"Assumes normal distribution. {int(conf*100)}% chance of losing LESS than this amount.")

                # Forecasted Volatility
                st.subheader("🔮 Volatility Forecast")

                with st.expander("ℹ️ Understanding Volatility Forecasts", expanded=False):
                    st.markdown("""
                    **Volatility** measures how much prices fluctuate. Higher volatility = higher risk and potential returns.

                    **Machine Learning Forecast**: Uses Random Forest models trained on historical data including:
                    - Technical indicators (RSI, MACD, Moving Averages)
                    - Past returns and volatility patterns
                    - Market conditions

                    **Interpretation**: Forecast shows expected price fluctuation range for the next few days.
                    """)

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
                    st.metric(f"Average Forecasted Daily Volatility (next {horizon} days)",
                             f"{avg_forecast:.2%}",
                             help=f"Expected average daily price fluctuation. Portfolio weighted average across {valid_forecasts} stocks.")
                else:
                    st.warning("Could not generate volatility forecasts. Please ensure models are trained.")

                # Visualizations
                st.header("📊 Portfolio Analysis Charts")

                with st.expander("ℹ️ Understanding the Charts", expanded=False):
                    st.markdown("""
                    **Portfolio Cumulative Returns**: Shows how $1 invested would grow over time
                    **Rolling Volatility**: Displays portfolio risk levels over time (30-day moving average)
                    **Sharpe Ratio**: Risk-adjusted performance over time (higher = better risk-adjusted returns)
                    """)

                # Portfolio Cumulative Returns
                st.subheader("Portfolio Growth Over Time")
                portfolio_df['Cumulative_Return'] = (1 + portfolio_df['Portfolio_Return']).cumprod()
                fig1 = go.Figure()
                fig1.add_trace(go.Scatter(x=portfolio_df.index, y=portfolio_df['Cumulative_Return'],
                                        mode='lines', name='Portfolio Value', line=dict(color='green')))
                fig1.update_layout(title="Portfolio Cumulative Returns (Starting Value = $1)",
                                 xaxis_title="Date", yaxis_title="Portfolio Value ($)")
                fig1.add_hline(y=1, line_dash="dash", line_color="red", annotation_text="Break-even")
                st.plotly_chart(fig1)

                # Rolling Volatility
                st.subheader("Portfolio Risk Levels Over Time")
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=portfolio_df.index, y=portfolio_df['Portfolio_Volatility'],
                                        mode='lines', name='30-Day Volatility', line=dict(color='orange')))
                fig2.update_layout(title="Rolling Portfolio Volatility (30-day moving average)",
                                 xaxis_title="Date", yaxis_title="Volatility (Daily %)")
                st.plotly_chart(fig2)

                # Sharpe Ratio over time
                if 'Sharpe_Ratio' in portfolio_df.columns:
                    st.subheader("Risk-Adjusted Performance Over Time")
                    fig3 = go.Figure()
                    fig3.add_trace(go.Scatter(x=portfolio_df.index, y=portfolio_df['Sharpe_Ratio'],
                                            mode='lines', name='Sharpe Ratio', line=dict(color='blue')))
                    fig3.update_layout(title="Rolling Sharpe Ratio (30-day, annualized)",
                                     xaxis_title="Date", yaxis_title="Sharpe Ratio")
                    fig3.add_hline(y=1, line_dash="dash", line_color="green", annotation_text="Good (Sharpe > 1)")
                    fig3.add_hline(y=2, line_dash="dash", line_color="red", annotation_text="Excellent (Sharpe > 2)")
                    st.plotly_chart(fig3)

                # VaR Backtesting
                st.header("🧪 Risk Model Validation")

                with st.expander("ℹ️ What is VaR Backtesting?", expanded=False):
                    st.markdown("""
                    **Backtesting** validates whether our VaR predictions were accurate historically.

                    **Key Metrics:**
                    - **Hit Rate**: Actual % of days when losses exceeded VaR predictions
                    - **Expected Hit Rate**: What we'd expect (e.g., 5% for 95% VaR)
                    - **Kupiec Test**: Statistical test to check if model is significantly different from expected

                    **Green = Good**: Model predictions match historical reality
                    **Red = Warning**: Model may be underestimating risk
                    """)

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
                        st.markdown("**Historical Simulation Method**")
                        hist_results = methods['Historical']
                        st.metric("Actual Hit Rate", f"{hist_results['hit_rate']:.1%}",
                                 help="Percentage of days when actual losses exceeded predicted VaR")
                        st.metric("Expected Hit Rate", f"{hist_results['expected_hit_rate']:.1%}",
                                 help="What we'd expect by chance")
                        st.metric("Statistical Significance (p-value)", f"{hist_results['p_value']:.3f}",
                                 help="Probability that results occurred by chance. <0.05 means model is significantly different from expected")
                        if hist_results['model_acceptance']:
                            st.success("✅ Model predictions are statistically valid")
                        else:
                            st.warning("⚠️ Model may be underestimating risk")

                    with col2:
                        st.markdown("**Variance-Covariance Method**")
                        vc_results = methods['Variance-Covariance']
                        st.metric("Actual Hit Rate", f"{vc_results['hit_rate']:.1%}")
                        st.metric("Expected Hit Rate", f"{vc_results['expected_hit_rate']:.1%}")
                        st.metric("Statistical Significance (p-value)", f"{vc_results['p_value']:.3f}")
                        if vc_results['model_acceptance']:
                            st.success("✅ Model predictions are statistically valid")
                        else:
                            st.warning("⚠️ Model may be underestimating risk")

                # Risk Assessment Summary
                st.header("🎯 Risk Assessment Summary")

                # Calculate risk score
                avg_var_95 = np.mean([methods['Historical'] for methods in var_results.values()])
                volatility_score = volatility
                sharpe_score = sharpe

                # Risk categorization
                if volatility < 0.15:  # Low volatility
                    risk_level = "🟢 LOW RISK"
                    risk_desc = "Conservative portfolio with stable returns"
                elif volatility < 0.25:  # Medium volatility
                    risk_level = "🟡 MODERATE RISK"
                    risk_desc = "Balanced risk-return profile"
                else:  # High volatility
                    risk_level = "🔴 HIGH RISK"
                    risk_desc = "Aggressive portfolio with high potential returns and losses"

                st.subheader(f"Overall Risk Assessment: {risk_level}")
                st.markdown(f"**{risk_desc}**")

                with st.expander("📋 Detailed Risk Analysis", expanded=False):
                    st.markdown(f"""
                    **Portfolio Statistics:**
                    - **Expected Annual Return**: {avg_return:.1%}
                    - **Annual Volatility**: {volatility:.1%}
                    - **Sharpe Ratio**: {sharpe:.2f}
                    - **95% Daily VaR**: {avg_var_95:.2%}

                    **Risk Interpretation:**
                    - Sharpe > 1: Good risk-adjusted returns
                    - Sharpe > 2: Excellent risk-adjusted returns
                    - VaR shows maximum expected daily loss
                    - Volatility indicates price fluctuation range

                    **Recommendations:**
                    - {'Consider more conservative assets' if volatility > 0.25 else 'Portfolio risk level appears appropriate'}
                    - {'Monitor closely during market volatility' if avg_var_95 > 0.03 else 'Regular portfolio review recommended'}
                    """)

                # Download option
                st.header("💾 Export Results")
                st.markdown("Download your complete portfolio analysis for record-keeping or further analysis.")

                csv = portfolio_df.to_csv()
                st.download_button("📥 Download Complete Portfolio Data (CSV)",
                                 csv, "portfolio_risk_analysis.csv", "text/csv",
                                 help="Includes all calculations, returns, and risk metrics")

    except Exception as e:
        st.error(f"❌ An error occurred during calculation: {e}")
        st.info("💡 Please check your inputs and try again. Common issues: insufficient data, invalid weights, or missing models.")

st.sidebar.markdown("---")
st.sidebar.markdown("**Instructions:** Select stocks, adjust weights, choose confidence levels and horizon, then click 'Run Prediction' to see results.")