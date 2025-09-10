import numpy as np
from scipy.stats import norm

def calculate_var_historical(returns, confidence=0.95):
    sorted_returns = np.sort(returns)
    index = int((1 - confidence) * len(sorted_returns))
    var = -sorted_returns[index]
    return var

def calculate_var_variance_covariance(returns, confidence=0.95):
    mean = np.mean(returns)
    std = np.std(returns)
    z = norm.ppf(1 - confidence)
    var = -(mean + z * std)
    return var

def calculate_var(returns, confidence=0.95, method='historical'):
    if method == 'historical':
        return calculate_var_historical(returns, confidence)
    elif method == 'variance_covariance':
        return calculate_var_variance_covariance(returns, confidence)
    else:
        raise ValueError("Method not supported. Choose 'historical' or 'variance_covariance'")