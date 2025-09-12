import numpy as np
from scipy.stats import norm

def calculate_var_historical(returns, confidence=0.95):
    """
    Calculate Value-at-Risk using historical simulation method.
    VaR is the maximum loss not exceeded with (1-confidence) probability.
    """
    if len(returns) < 30:
        raise ValueError("Insufficient data for VaR calculation. Need at least 30 observations.")

    # Sort returns in ascending order (worst to best)
    sorted_returns = np.sort(returns)

    # Find the index for the (1-confidence) quantile
    # For 95% confidence, we want the 5th percentile (worst 5% of returns)
    index = int(np.ceil((1 - confidence) * len(sorted_returns))) - 1

    # Ensure index is within bounds
    index = max(0, min(index, len(sorted_returns) - 1))

    # VaR is the negative of the quantile (since returns are usually negative for losses)
    var = -sorted_returns[index]
    return max(0, var)  # VaR should be positive

def calculate_var_variance_covariance(returns, confidence=0.95):
    """
    Calculate Value-at-Risk using variance-covariance method.
    Assumes normal distribution of returns.
    """
    if len(returns) < 30:
        raise ValueError("Insufficient data for VaR calculation. Need at least 30 observations.")

    mean = np.mean(returns)
    std = np.std(returns, ddof=1)  # Use sample standard deviation

    if std == 0:
        return 0.0  # No volatility means no risk

    z = norm.ppf(1 - confidence)
    var = -(mean + z * std)
    return max(0, var)  # VaR should be positive

def calculate_portfolio_var_historical(portfolio_returns, confidence=0.95):
    """
    Calculate portfolio VaR using historical simulation.
    """
    return calculate_var_historical(portfolio_returns, confidence)

def calculate_portfolio_var_variance_covariance(returns_matrix, weights, confidence=0.95):
    """
    Calculate portfolio VaR using variance-covariance method with correlation.
    """
    if len(returns_matrix) < 30:
        raise ValueError("Insufficient data for VaR calculation. Need at least 30 observations.")

    # Calculate covariance matrix
    cov_matrix = np.cov(returns_matrix.T, ddof=1)

    # Calculate portfolio variance
    portfolio_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    portfolio_std = np.sqrt(portfolio_variance)

    if portfolio_std == 0:
        return 0.0

    # Calculate portfolio mean return
    portfolio_mean = np.dot(weights, np.mean(returns_matrix, axis=0))

    z = norm.ppf(1 - confidence)
    var = -(portfolio_mean + z * portfolio_std)
    return max(0, var)

def calculate_var(returns, confidence=0.95, method='historical'):
    """
    Main VaR calculation function with error handling.
    """
    try:
        if len(returns) == 0:
            raise ValueError("Empty returns array provided")

        if method == 'historical':
            return calculate_var_historical(returns, confidence)
        elif method == 'variance_covariance':
            return calculate_var_variance_covariance(returns, confidence)
        else:
            raise ValueError("Method not supported. Choose 'historical' or 'variance_covariance'")
    except ValueError as e:
        # Re-raise ValueError for proper error handling
        raise e
    except Exception as e:
        print(f"Error calculating VaR: {e}")
        return 0.0

def backtest_var(returns, var_values, confidence=0.95):
    """
    Backtest VaR predictions to evaluate model performance.

    Returns:
        dict: Backtesting statistics including hit rate, expected vs actual exceedances
    """
    if len(returns) != len(var_values):
        raise ValueError("Returns and VaR values must have the same length")

    if len(returns) < 30:
        raise ValueError("Insufficient data for backtesting")

    # Calculate expected exceedances
    expected_exceedances = (1 - confidence) * len(returns)

    # Count actual exceedances (losses worse than VaR)
    actual_exceedances = np.sum(returns < -var_values)

    # Hit rate (should be close to 1-confidence)
    hit_rate = actual_exceedances / len(returns)

    # Kupiec test statistic (likelihood ratio test)
    if actual_exceedances == 0:
        kupiec_stat = float('inf')  # Perfect model
        p_value = 1.0
    else:
        p1 = actual_exceedances / len(returns)
        p0 = 1 - confidence

        if p1 == p0:
            kupiec_stat = 0
            p_value = 1.0
        else:
            kupiec_stat = -2 * np.log(((1-p0)**(len(returns)-actual_exceedances) * p0**actual_exceedances) /
                                     ((1-p1)**(len(returns)-actual_exceedances) * p1**actual_exceedances))
            # Approximate p-value using chi-square distribution
            from scipy.stats import chi2
            p_value = 1 - chi2.cdf(kupiec_stat, 1)

    return {
        'total_observations': len(returns),
        'expected_exceedances': expected_exceedances,
        'actual_exceedances': actual_exceedances,
        'hit_rate': hit_rate,
        'expected_hit_rate': 1 - confidence,
        'kupiec_test_statistic': kupiec_stat,
        'p_value': p_value,
        'model_acceptance': p_value > 0.05  # Accept if p-value > 5%
    }