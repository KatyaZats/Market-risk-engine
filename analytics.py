# analytics.py
import numpy as np
import pandas as pd
from scipy.stats import norm

from metrics import historical_var, expected_shortfall

def rolling_historical_var(returns, window=100, alpha=0.05):
    """
    Compute rolling historical Value-at-Risk (VaR) using empirical quantiles.

    Args:
        returns (pd.Series): Time series of returns.
        window (int): Rolling window size.
        alpha (float): Confidence level (e.g. 0.05 for 5% VaR).

    Returns:
        pd.Series: Rolling VaR series.
    """
    return returns.rolling(window).quantile(alpha)

def rolling_volatility(returns, window=100):
    """
    Compute rolling volatility (standard deviation of returns).

    Args:
        returns (pd.Series): Time series of returns.
        window (int): Rolling window size.

    Returns:
        pd.Series: Rolling volatility series.
    """
    return returns.rolling(window).std()

def rolling_parametric_var(returns, window=100, alpha=0.05):
    """
    Compute rolling parametric (Gaussian) VaR.

    VaR is estimated as: mean + z * std, assuming normal distribution.

    Args:
        returns (pd.Series): Time series of returns.
        window (int): Rolling window size.
        alpha (float): Confidence level.

    Returns:
        pd.Series: Rolling parametric VaR series.
    """
    mu = returns.rolling(window).mean()
    sigma = returns.rolling(window).std()
    return mu + sigma * norm.ppf(alpha)

def rolling_expected_shortfall(returns, window=100, alpha=0.05):
    """
    Compute rolling Expected Shortfall (ES / CVaR).

    Args:
        returns (pd.Series): Time series of returns.
        window (int): Rolling window size.
        alpha (float): Tail probability.

    Returns:
        pd.Series: Rolling ES series.
    """
    return returns.rolling(window).apply(\
        lambda x: expected_shortfall(x, alpha),\
        raw=False)

def var_time_window(returns, windows=[50, 100, 250]):
    """
    Compute historical VaR over multiple lookback windows.

    Args:
        returns (pd.Series): Time series of returns.
        windows (list[int]): List of window sizes.

    Returns:
        dict: Mapping of window size -> VaR value.
    """
    results = {}
    for w in windows:
        subset = returns[-w:]
        results[w] = historical_var(subset)
    return results

def apply_scenarios(returns, scenario_funcs):
    """
    Apply stress scenarios to returns.

    Args:
        returns (pd.Series): Base return series.
        scenario_funcs (dict): Mapping of scenario name -> function.

    Returns:
        dict: Mapping of scenario name -> shocked returns series.
    """
    results = {}
    for name, func in scenario_funcs.items():
        shocked_returns = func(returns.copy())
        results[name] = shocked_returns
    return results

def var_breach(returns, var_series):
    """
    Identify VaR breaches.

    A breach occurs when actual return is below the VaR threshold.

    Args:
        returns (pd.Series): Actual returns.
        var_series (pd.Series): VaR estimates.

    Returns:
        pd.Series: Boolean series indicating breaches.
    """
    return returns < var_series

def ewma_volatility(returns, span=20):
    """
    Compute exponentially weighted volatility.

    Args:
        returns (pd.Series): Return series.
        span (int): Decay parameter (higher = slower decay).

    Returns:
        pd.Series: EWMA volatility.
    """
    return returns.ewm(span=span).std()

def ewma_var(returns, alpha=0.05, span=20):
    """
    Compute parametric VaR using EWMA volatility.

    Args:
        returns (pd.Series): Return series.
        alpha (float): Tail probability.
        span (int): EWMA span.

    Returns:
        pd.Series: EWMA VaR.
    """
    sigma = returns.ewm(span=span).std()
    z = norm.ppf(alpha)
    return z * sigma