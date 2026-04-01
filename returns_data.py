# returns_data.py
import pandas as pd
import yfinance as yf

def load_csv(path):
    """Load prices data from csv file."""
    df = pd.read_csv(path, parse_dates=True, index_col=0)
    return df['Close']

def load_yahoo(ticker, start, end):
    """Load prices data from Yahoo Finance."""
    data = yf.download(ticker, start=start, end=end)
    return data['Close']

def compute_returns(prices, method="simple"):
    """Compute simple or log returns from prices."""
    if method == "simple":
        return prices.pct_change().dropna()
    
    elif method == "log":
        return np.log(prices / prices.shift(1)).dropna()
    
    else:
        raise ValueError("method must be 'simple' or 'log'")
