# Market Risk Engine: VaR, ES, and Backtesting

This project implements a simple market risk analysis framework in Python, focusing on Value-at-Risk (VaR) and Expected Shortfall (ES).

## Features

- Historical and parametric VaR
- Expected Shortfall (ES)
- Rolling risk metrics (volatility, VaR, ES)
- VaR backtesting (breach rates, clustering)
- Stress scenario analysis
- EWMA-based volatility and VaR

## Data

Financial data is sourced using Yahoo Finance (`yfinance`), and returns are computed from price series.

## Key Insights

- VaR models underestimate risk during periods of high volatility.
- Parametric VaR underestimates tail risk due to the normality assumption.
- Breaches are clustered, indicating time-varying risk and volatility clustering.
- Expected Shortfall reveals heavier tails than implied by VaR.
- EWMA improves responsiveness but does not fully resolve model limitations.


## Structure

- `returns_data.py` — data loading and return computation  
- `metrics.py` — core risk measures (VaR, ES)  
- `analytics.py` — rolling metrics, scenarios, diagnostics  
- `risk_analysis.ipynb` — exploratory analysis and results  

## Future Work

- Statistical backtesting (e.g., Kupiec test)
- Filtered Historical Simulation (FHS)
- Alternative distributions (e.g., Student-t)
- Multi-asset portfolio risk

---

This project is a work in progress and will be extended with more advanced risk modeling techniques.
