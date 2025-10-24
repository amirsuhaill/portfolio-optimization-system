"""
Portfolio Optimization System using Modern Portfolio Theory (MPT)
==================================================================

This system implements Harry Markowitz's Modern Portfolio Theory to construct
optimal investment portfolios that maximize returns while minimizing risk.

Author: Quantitative Portfolio Analysis Team
Date: October 2025
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# -----------------------------
# Plot styles (with fallback)
# -----------------------------
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except Exception:
    plt.style.use('seaborn-darkgrid')
sns.set_palette("husl")


# ============================================================================
# SECTION 1: DATA ACQUISITION
# ============================================================================

def fetch_stock_data(tickers, start_date, end_date):
    """
    Fetch historical stock price data from Yahoo Finance.
    Returns adjusted closing prices for all tickers (columns).
    """
    print(f"Fetching data for {len(tickers)} stocks from {start_date} to {end_date}...")
    df = yf.download(tickers, start=start_date, end=end_date, progress=False)
    if df is None or df.empty:
        raise RuntimeError("No data returned from Yahoo Finance. Check tickers or internet connectivity.")
    if 'Adj Close' not in df.columns:
        raise RuntimeError("Yahoo response missing 'Adj Close'. Try again later.")

    prices = df['Adj Close'].copy()

    # Handle single ticker case -> ensure DataFrame with named column
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    # Drop columns that are all NaN (delisted / bad symbols)
    prices = prices.dropna(axis=1, how='all')

    if prices.empty:
        raise RuntimeError("All tickers returned NaNs. Replace tickers or pick another date range.")

    # Forward-fill occasional gaps, then drop any remaining leading NaNs
    prices = prices.ffill().dropna()

    print(f"Successfully fetched {len(prices)} days of data for {len(prices.columns)} stocks")
    return prices


# ============================================================================
# SECTION 2: RETURN CALCULATIONS
# ============================================================================

def calculate_returns(prices):
    """
    Daily percentage returns from price data.
    """
    returns = prices.pct_change().dropna()
    return returns


def calculate_portfolio_metrics(weights, mean_returns, cov_matrix, risk_free_rate=0.02):
    """
    Portfolio return, volatility, and Sharpe ratio.
    All inputs are daily stats; results annualized with 252 trading days.
    """
    weights = np.asarray(weights)
    # Annualized return
    port_ret = np.dot(weights, mean_returns) * 252.0
    # Annualized variance -> volatility
    port_var = float(weights @ (cov_matrix * 252.0) @ weights.T)
    port_vol = np.sqrt(max(port_var, 0.0))
    # Sharpe
    sharpe = (port_ret - risk_free_rate) / port_vol if port_vol > 0 else -np.inf
    return port_ret, port_vol, sharpe


# ============================================================================
# SECTION 3: PORTFOLIO OPTIMIZATION
# ============================================================================

def negative_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
    ret, vol, sharpe = calculate_portfolio_metrics(weights, mean_returns, cov_matrix, risk_free_rate)
    return -sharpe


def portfolio_volatility(weights, mean_returns, cov_matrix):
    _, vol, _ = calculate_portfolio_metrics(weights, mean_returns, cov_matrix)
    return vol


def optimize_portfolio(mean_returns, cov_matrix, risk_free_rate=0.02, optimization_type='sharpe'):
    """
    optimization_type: 'sharpe' or 'min_vol'
    """
    n_assets = len(mean_returns)
    init_weights = np.full(n_assets, 1.0 / n_assets)
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},)
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))

    if optimization_type == 'sharpe':
        objective = lambda w: negative_sharpe_ratio(w, mean_returns, cov_matrix, risk_free_rate)
    elif optimization_type == 'min_vol':
        objective = lambda w: portfolio_volatility(w, mean_returns, cov_matrix)
    else:
        raise ValueError("optimization_type must be 'sharpe' or 'min_vol'")

    res = minimize(
        objective,
        init_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-9}
    )

    if not res.success:
        raise RuntimeError(f"Optimization failed: {res.message}")

    w = res.x
    ret, vol, sharpe = calculate_portfolio_metrics(w, mean_returns, cov_matrix, risk_free_rate)
    return {'weights': w, 'return': ret, 'volatility': vol, 'sharpe': sharpe, 'success': True}


def generate_efficient_frontier(mean_returns, cov_matrix, risk_free_rate=0.02, num_portfolios=50):
    """
    For a grid of target returns, minimize volatility subject to sum(weights)=1 and dot(w, mean)=target.
    """
    n_assets = len(mean_returns)
    results = []

    # Target return grid between min and max annualized mean asset returns
    min_ret = float(mean_returns.min()) * 252.0
    max_ret = float(mean_returns.max()) * 252.0
    # Guard against degenerate case
    if np.isclose(min_ret, max_ret):
        min_ret *= 0.9
        max_ret *= 1.1
    target_returns = np.linspace(min_ret, max_ret, num_portfolios)

    init_weights = np.full(n_assets, 1.0 / n_assets)
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))

    for target in target_returns:
        constraints = (
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},
            {'type': 'eq', 'fun': lambda x, t=target: np.dot(x, mean_returns) * 252.0 - t},
        )
        res = minimize(
            lambda w: portfolio_volatility(w, mean_returns, cov_matrix),
            init_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
        if res.success:
            r, v, s = calculate_portfolio_metrics(res.x, mean_returns, cov_matrix, risk_free_rate)
            results.append({'return': r, 'volatility': v, 'sharpe': s})

    return pd.DataFrame(results)


# ============================================================================
# SECTION 4: VISUALIZATION
# ============================================================================

def plot_efficient_frontier(frontier_df, optimal_portfolio, min_vol_portfolio, tickers):
    fig, ax = plt.subplots(figsize=(14, 8))

    sc = ax.scatter(
        frontier_df['volatility'] * 100.0,
        frontier_df['return'] * 100.0,
        c=frontier_df['sharpe'],
        cmap='viridis',
        s=50,
        alpha=0.8,
        edgecolors='black',
        linewidth=0.5,
        label='Efficient Frontier'
    )

    ax.scatter(
        optimal_portfolio['volatility'] * 100.0,
        optimal_portfolio['return'] * 100.0,
        marker='*',
        color='red',
        s=500,
        edgecolors='black',
        linewidth=2,
        label='Maximum Sharpe',
        zorder=5
    )

    ax.scatter(
        min_vol_portfolio['volatility'] * 100.0,
        min_vol_portfolio['return'] * 100.0,
        marker='D',
        color='blue',
        s=300,
        edgecolors='black',
        linewidth=2,
        label='Minimum Volatility',
        zorder=5
    )

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('Sharpe Ratio', rotation=270, labelpad=25, fontsize=12)

    ax.set_xlabel('Portfolio Volatility (Annual %)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Portfolio Return (Annual %)', fontsize=14, fontweight='bold')
    ax.set_title(
        f'Efficient Frontier - Modern Portfolio Theory\nPortfolio: {", ".join(tickers)}',
        fontsize=16, fontweight='bold', pad=20
    )
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper left', fontsize=12, framealpha=0.9)

    ax.annotate(
        f'Sharpe: {optimal_portfolio["sharpe"]:.3f}',
        xy=(optimal_portfolio['volatility'] * 100.0, optimal_portfolio['return'] * 100.0),
        xytext=(10, 10),
        textcoords='offset points',
        fontsize=10,
        bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0')
    )

    plt.tight_layout()
    return fig


def plot_portfolio_composition(weights, tickers, title):
    fig, ax = plt.subplots(figsize=(10, 8))

    threshold = 0.01
    sig = [(t, float(w)) for t, w in zip(tickers, weights) if w > threshold]
    if len(sig) < len(weights):
        other = float(np.sum([w for w in weights if w <= threshold]))
        if other > 0:
            sig.append(('Others', other))

    labels, sizes = zip(*sig) if sig else ([], [])
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels))) if labels else None

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90,
        colors=colors,
        textprops={'fontsize': 11, 'fontweight': 'bold'}
    )
    for autot in autotexts:
        autot.set_color('white')
        autot.set_fontsize(10)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    return fig


def plot_returns_correlation(returns):
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = returns.corr()
    sns.heatmap(
        corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True,
        linewidths=1, cbar_kws={'shrink': 0.8}, ax=ax
    )
    ax.set_title('Stock Returns Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    return fig


# ============================================================================
# SECTION 5: PORTFOLIO REBALANCING SIMULATION
# ============================================================================

def simulate_rebalancing(prices, target_weights, rebalance_freq='Q'):
    """
    Simulate portfolio with periodic rebalancing.
    Correct logic:
      - Hold shares between rebalances
      - On each rebalance date, compute current value, then reallocate to target_weights
    """
    if prices.isnull().values.any():
        prices = prices.ffill().dropna()

    dates = prices.index
    cols = prices.columns.tolist()
    target_weights = np.asarray(target_weights, dtype=float)
    target_weights = target_weights / target_weights.sum()  # normalize safety

    initial_value = 10_000.0
    portfolio_value = pd.DataFrame(index=dates, columns=['Total'], dtype=float)
    portfolio_value.iloc[0, 0] = initial_value

    # Determine rebalance dates (first day of each period)
    rebalance_dates = prices.resample(rebalance_freq).first().index
    rebalance_set = set(rebalance_dates)

    # Initialize shares at first date
    shares = {}
    first_date = dates[0]
    first_prices = prices.loc[first_date]
    for t, w in zip(cols, target_weights):
        alloc = initial_value * w
        shares[t] = 0.0 if first_prices[t] <= 0 or np.isnan(first_prices[t]) else alloc / first_prices[t]

    # Iterate over all dates
    for i, d in enumerate(dates):
        px = prices.loc[d]
        # Rebalance if this is a scheduled date and not the first day
        if d in rebalance_set and i != 0:
            # Current value = value of existing shares at today's prices
            current_value = float(sum(shares[t] * px[t] for t in cols))
            # Reallocate to target weights at today's prices
            for t, w in zip(cols, target_weights):
                alloc = current_value * w
                shares[t] = 0.0 if px[t] <= 0 or np.isnan(px[t]) else alloc / px[t]

        # Compute total value for the day
        total = float(sum(shares[t] * px[t] for t in cols))
        portfolio_value.loc[d, 'Total'] = total

    return portfolio_value.astype(float)


def plot_portfolio_performance(portfolio_value, prices):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # Normalize each asset to initial 10k to compare Buy&Hold vs Optimized
    normalized_prices = prices / prices.iloc[0] * 10_000.0

    ax1.plot(portfolio_value.index, portfolio_value['Total'],
             linewidth=2.5, label='Optimized Portfolio', color='darkgreen')

    for col in normalized_prices.columns:
        ax1.plot(normalized_prices.index, normalized_prices[col],
                 alpha=0.5, linewidth=1, linestyle='--', label=f'{col} (Buy & Hold)')

    # De-duplicate legend entries
    handles, labels = ax1.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax1.legend(uniq.values(), uniq.keys(), loc='best', fontsize=9)

    ax1.set_ylabel('Portfolio Value ($)', fontsize=12, fontweight='bold')
    ax1.set_title('Portfolio Performance with Periodic Rebalancing', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Cumulative return of optimized portfolio
    port_ret = portfolio_value['Total'].pct_change().fillna(0.0)
    cum = (1.0 + port_ret).cumprod()

    ax2.plot(cum.index, (cum - 1.0) * 100.0, linewidth=2.5, color='darkblue', label='Cumulative Return (%)')
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
    ax2.fill_between(cum.index, 0, (cum - 1.0) * 100.0, alpha=0.3)
    ax2.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Cumulative Return (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Cumulative Returns - Optimized Portfolio', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=10)

    plt.tight_layout()
    return fig


# ============================================================================
# SECTION 6: MAIN EXECUTION
# ============================================================================

def display_portfolio_summary(portfolio, tickers, name):
    print(f"\n{'='*70}")
    print(f"{name:^70}")
    print(f"{'='*70}")
    print(f"\n{'Metric':<30} {'Value':>15}")
    print(f"{'-'*50}")
    print(f"{'Expected Annual Return':<30} {portfolio['return']*100:>14.2f}%")
    print(f"{'Annual Volatility (Risk)':<30} {portfolio['volatility']*100:>14.2f}%")
    print(f"{'Sharpe Ratio':<30} {portfolio['sharpe']:>15.3f}")
    print(f"\n{'Optimal Weights:':^50}")
    print(f"{'-'*50}")
    for ticker, weight in zip(tickers, portfolio['weights']):
        print(f"{ticker:<30} {weight*100:>14.2f}%")
    print(f"{'='*70}\n")


def main():
    print("\n" + "="*70)
    print("PORTFOLIO OPTIMIZATION SYSTEM - MODERN PORTFOLIO THEORY".center(70))
    print("="*70 + "\n")

    # Configuration
    TICKERS = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'TSLA', 'JPM', 'V', 'NVDA']
    END_DATE = datetime.now().strftime('%Y-%m-%d')
    START_DATE = (datetime.now() - timedelta(days=3*365)).strftime('%Y-%m-%d')
    RISK_FREE_RATE = 0.02  # 2% annual risk-free rate

    # Step 1: Fetch data
    print("STEP 1: DATA ACQUISITION")
    print("-" * 70)
    prices = fetch_stock_data(TICKERS, START_DATE, END_DATE)

    # Step 2: Calculate returns
    print("\nSTEP 2: RETURN CALCULATIONS")
    print("-" * 70)
    returns = calculate_returns(prices)
    mean_returns = returns.mean()
    cov_matrix = returns.cov()
    print(f"Calculated daily returns for {len(returns)} trading days")
    print(f"\nAnnualized Mean Returns:")
    for ticker in returns.columns:
        print(f"  {ticker}: {mean_returns[ticker]*252*100:.2f}%")

    # Step 3: Optimize portfolios
    print("\nSTEP 3: PORTFOLIO OPTIMIZATION")
    print("-" * 70)
    optimal_portfolio = optimize_portfolio(mean_returns, cov_matrix, RISK_FREE_RATE, optimization_type='sharpe')
    min_vol_portfolio = optimize_portfolio(mean_returns, cov_matrix, RISK_FREE_RATE, optimization_type='min_vol')

    # Display results
    display_portfolio_summary(optimal_portfolio, returns.columns, "MAXIMUM SHARPE RATIO PORTFOLIO")
    display_portfolio_summary(min_vol_portfolio, returns.columns, "MINIMUM VOLATILITY PORTFOLIO")

    # Step 4: Efficient frontier
    print("STEP 4: GENERATING EFFICIENT FRONTIER")
    print("-" * 70)
    frontier_df = generate_efficient_frontier(mean_returns, cov_matrix, RISK_FREE_RATE)
    print(f"Generated {len(frontier_df)} optimal portfolios along the efficient frontier")

    # Step 5: Visualizations
    print("\nSTEP 5: CREATING VISUALIZATIONS")
    print("-" * 70)

    fig1 = plot_efficient_frontier(frontier_df, optimal_portfolio, min_vol_portfolio, returns.columns)
    plt.savefig('efficient_frontier.png', dpi=300, bbox_inches='tight')
    print("✓ Efficient Frontier plot saved as 'efficient_frontier.png'")

    fig2 = plot_portfolio_composition(
        optimal_portfolio['weights'],
        returns.columns,
        'Optimal Portfolio Composition (Max Sharpe)'
    )
    plt.savefig('optimal_portfolio_composition.png', dpi=300, bbox_inches='tight')
    print("✓ Portfolio composition plot saved as 'optimal_portfolio_composition.png'")

    fig3 = plot_returns_correlation(returns)
    plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
    print("✓ Correlation matrix saved as 'correlation_matrix.png'")

    # Step 6: Rebalancing simulation
    print("\nSTEP 6: PORTFOLIO REBALANCING SIMULATION")
    print("-" * 70)
    portfolio_value = simulate_rebalancing(prices, optimal_portfolio['weights'], rebalance_freq='Q')

    initial_value = float(portfolio_value.iloc[0]['Total'])
    final_value = float(portfolio_value.iloc[-1]['Total'])
    total_return = (final_value - initial_value) / initial_value * 100.0

    print(f"Initial Portfolio Value: ${initial_value:,.2f}")
    print(f"Final   Portfolio Value: ${final_value:,.2f}")
    print(f"Total Return: {total_return:.2f}%")

    fig4 = plot_portfolio_performance(portfolio_value, prices)
    plt.savefig('portfolio_performance.png', dpi=300, bbox_inches='tight')
    print("✓ Portfolio performance plot saved as 'portfolio_performance.png'")

    # Show all plots
    plt.show()

    print("\n" + "="*70)
    print("OPTIMIZATION COMPLETE - ALL VISUALIZATIONS GENERATED".center(70))
    print("="*70 + "\n")

    return {
        'prices': prices,
        'returns': returns,
        'optimal_portfolio': optimal_portfolio,
        'min_vol_portfolio': min_vol_portfolio,
        'frontier': frontier_df,
        'portfolio_value': portfolio_value
    }


# ============================================================================
# EDUCATIONAL SECTION: MODERN PORTFOLIO THEORY EXPLAINED
# ============================================================================

def print_mpt_explanation():
    explanation = """
    ╔═══════════════════════════════════════════════════════════════════════╗
    ║         MODERN PORTFOLIO THEORY (MPT) - THEORETICAL FRAMEWORK         ║
    ╚═══════════════════════════════════════════════════════════════════════╝
    [Truncated for brevity in runtime...]
    """
    print(explanation)


# ============================================================================
# EXECUTE PROGRAM
# ============================================================================

if __name__ == "__main__":
    print_mpt_explanation()
    results = main()
    print("\n📊 Results stored in 'results' dictionary for further analysis")
    print("📈 All visualizations saved as PNG files in the current directory")
    print("\n✨ Portfolio Optimization Complete! ✨\n")