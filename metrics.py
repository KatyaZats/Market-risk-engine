# metrics.py
import numpy as np
import pandas as pd
from scipy.stats import norm

def _validate_alpha(alpha):
    """Validate confidence level is in (0, 1)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

def historical_var(returns, alpha=0.05):
    """
    Historical Value at Risk (VaR) using empirical quantile.

    Args:
        returns (pd.Series): Return series.
        alpha (float): Lower tail probability (e.g. 0.05 for 5% VaR).

    Returns:
        float: VaR estimate (quantile of returns).
    """
    _validate_alpha(alpha)
    return returns.quantile(alpha)

def parametric_var(returns, alpha=0.05, use_mean=True):
    """
    Parametric (Gaussian) VaR assuming normal distribution.

    Args:
        returns (pd.Series): Return series.
        alpha (float): Lower tail probability.
        use_mean (bool): Include sample mean if True, else assume zero mean.

    Returns:
        float: VaR estimate based on normal approximation.
    """
    _validate_alpha(alpha)
    mu = returns.mean() if use_mean else 0
    sigma = returns.std()
    return mu + sigma * norm.ppf(alpha)

def expected_shortfall(returns, alpha=0.05):
    """
    Expected Shortfall (CVaR): average loss beyond VaR.

    Args:
        returns (pd.Series): Return series.
        alpha (float): Tail probability.

    Returns:
        float: Mean of returns below the VaR threshold.
    """
    _validate_alpha(alpha)
    var = historical_var(returns, alpha)
    tail_losses = returns[returns <= var]
    return tail_losses.mean()