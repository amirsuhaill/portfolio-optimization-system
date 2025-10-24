# Portfolio Optimization System: Modern Portfolio Theory (MPT)

This project implements Harry Markowitz’s Modern Portfolio Theory in Python to construct optimal investment portfolios that maximize returns while minimizing risk.

## Features

- **Fetch historical stock data** from Yahoo Finance using yfinance
- **Calculate daily and annualized returns, volatility, and Sharpe ratio**
- **Optimize portfolio composition** using the Sharpe ratio or minimum volatility via scipy.optimize.minimize
- **Generate and visualize the Efficient Frontier**
- **Visualize portfolio composition and asset correlation**
- **Simulate periodic rebalancing** and compare Buy & Hold vs Optimized strategies
- **Save key visualizations** as PNG files

## Usage

1. Clone the repository.
2. Ensure Python 3.8+ and required packages (see requirements.txt) are installed.
3. Run the main script:
