"""
analysis.py
===========

Reusable functions for portfolio return and risk analysis.

Everything in here works on plain pandas objects:
    * a "prices" DataFrame: one column per ticker, one row per trading day
    * a "returns" DataFrame: daily percentage changes of those prices

The same functions are used by the command line script (run_analysis.py),
the notebook and the Streamlit app, so the numbers always match.

This is a risk analysis tool only. Nothing here is a recommendation to
buy or sell anything.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings used by default across the project
# ---------------------------------------------------------------------------

# Eight FTSE 100 shares from different sectors, plus a UK government bond ETF.
DEFAULT_TICKERS = [
    "HSBA.L",  # HSBC (banking)
    "SHEL.L",  # Shell (oil and gas)
    "AZN.L",   # AstraZeneca (pharmaceuticals)
    "ULVR.L",  # Unilever (consumer goods)
    "BP.L",    # BP (oil and gas)
    "GSK.L",   # GSK (pharmaceuticals)
    "RIO.L",   # Rio Tinto (mining)
    "LSEG.L",  # London Stock Exchange Group (financial data)
    "IGLT.L",  # iShares Core UK Gilts ETF (government bonds)
]

# The FTSE 100 index is the benchmark we compare the portfolio against.
BENCHMARK = "^FTSE"

# Five full calendar years. This window includes the COVID crash (early 2020)
# and the 2022 sell-off, so the drawdown chart has something to show.
DEFAULT_START = "2020-01-01"
DEFAULT_END = "2024-12-31"

# Risk-free rate assumption (annual, as a decimal).
# 2.5% is a round figure close to the average UK Bank Rate over 2020 to 2024
# (it was near 0.1% in 2020-21 and above 5% in 2023-24).
RISK_FREE_RATE = 0.025

# There are roughly 252 trading days in a year. We use this to turn daily
# numbers into annual ones.
TRADING_DAYS = 252

# Where the offline copy of the prices is stored.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "prices.csv"


# ---------------------------------------------------------------------------
# 1. Getting the data
# ---------------------------------------------------------------------------

def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted daily close prices from Yahoo Finance.

    "Adjusted" means the prices are corrected for dividends and share splits,
    so a simple percentage change gives the total return.

    Tickers that fail to download are dropped (their column would be empty).
    Returns an empty DataFrame if nothing downloads at all.
    """
    import yfinance as yf  # imported here so the rest of the module works without it

    if not tickers:
        return pd.DataFrame()

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,   # gives adjusted prices in the "Close" column
        progress=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()

    prices = raw["Close"]
    # With a single ticker yfinance can return a Series; make it a DataFrame.
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    # Drop any ticker that came back completely empty (bad symbol).
    prices = prices.dropna(axis=1, how="all")
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "Date"
    return prices


def save_prices(prices: pd.DataFrame, path: Path = DATA_FILE) -> None:
    """Save prices to CSV so the project also works offline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)


def load_saved_prices(path: Path = DATA_FILE) -> pd.DataFrame:
    """Read the offline CSV copy. Returns an empty DataFrame if it is missing."""
    if not Path(path).exists():
        return pd.DataFrame()
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def get_prices(tickers: list[str], start: str, end: str,
               path: Path = DATA_FILE) -> pd.DataFrame:
    """Try the internet first, then fall back to the saved CSV.

    The fallback only returns the tickers and dates that are in the CSV.
    """
    try:
        prices = download_prices(tickers, start, end)
    except Exception:  # no internet, Yahoo is down, etc.
        prices = pd.DataFrame()

    if prices.empty:
        saved = load_saved_prices(path)
        if saved.empty:
            return saved
        available = [t for t in tickers if t in saved.columns]
        prices = saved.loc[start:end, available]

    return prices


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Line up all tickers on the same trading days.

    Different markets have slightly different holidays, so we carry the last
    known price forward over small gaps, then drop rows at the start where a
    ticker has no history yet.
    """
    return prices.sort_index().ffill().dropna()


# ---------------------------------------------------------------------------
# 2. Returns and risk for each asset
# ---------------------------------------------------------------------------

def daily_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Daily simple return: today's price / yesterday's price - 1."""
    return prices.pct_change().dropna(how="all")


def annualised_return(returns: pd.DataFrame | pd.Series) -> pd.Series | float:
    """Compound annual growth rate implied by a series of daily returns.

    We grow 1 unit of money by every daily return, then scale the total
    growth to a one-year period.
    """
    growth = (1 + returns).prod()
    years = len(returns) / TRADING_DAYS
    return growth ** (1 / years) - 1


def annualised_volatility(returns: pd.DataFrame | pd.Series) -> pd.Series | float:
    """Standard deviation of daily returns scaled to a year.

    Volatility grows with the square root of time, hence sqrt(252).
    """
    return returns.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(returns: pd.DataFrame | pd.Series,
                 risk_free_rate: float = RISK_FREE_RATE) -> pd.Series | float:
    """Extra return earned per unit of risk.

    Sharpe = (annualised return - risk-free rate) / annualised volatility
    """
    return (annualised_return(returns) - risk_free_rate) / annualised_volatility(returns)


# ---------------------------------------------------------------------------
# 3. Portfolio and benchmark
# ---------------------------------------------------------------------------

def portfolio_returns(returns: pd.DataFrame, weights=None) -> pd.Series:
    """Daily return of a portfolio with fixed weights.

    If no weights are given, every asset gets the same weight (equal weight).
    Fixed weights every day means the portfolio is quietly rebalanced back to
    those weights each day.
    """
    if weights is None:
        weights = np.ones(returns.shape[1]) / returns.shape[1]
    weights = np.asarray(weights, dtype=float)
    return pd.Series(returns.values @ weights, index=returns.index, name="Portfolio")


def cumulative_returns(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Value of 1 unit invested at the start, minus 1 (so 0.25 means +25%)."""
    return (1 + returns).cumprod() - 1


# ---------------------------------------------------------------------------
# 4. Drawdowns
# ---------------------------------------------------------------------------

def drawdown_series(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """How far below its previous peak the investment is on each day.

    0 means at a new high. -0.30 means 30% below the highest value so far.
    """
    wealth = (1 + returns).cumprod()
    # Include the starting value of 1 so a fall on day one counts.
    running_peak = wealth.cummax().clip(lower=1.0)
    return wealth / running_peak - 1


def max_drawdown(returns: pd.DataFrame | pd.Series) -> pd.Series | float:
    """The worst peak-to-trough fall over the whole period (a negative number)."""
    return drawdown_series(returns).min()


# ---------------------------------------------------------------------------
# 5. Correlation
# ---------------------------------------------------------------------------

def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of daily returns between every pair of assets."""
    return returns.corr()


# ---------------------------------------------------------------------------
# 6. Random portfolios and the efficient frontier
# ---------------------------------------------------------------------------

def simulate_portfolios(returns: pd.DataFrame, n_portfolios: int = 5000,
                        risk_free_rate: float = RISK_FREE_RATE,
                        seed: int = 42) -> pd.DataFrame:
    """Try many random weightings and record return, volatility and Sharpe.

    This follows classic mean-variance theory:
        expected return = weights . mean daily returns * 252
        volatility      = sqrt(weights' . covariance . weights) * sqrt(252)
    Weights are random, positive and add up to 1 (no short selling).
    """
    rng = np.random.default_rng(seed)  # fixed seed so results repeat
    mean_daily = returns.mean().values
    cov_daily = returns.cov().values
    n_assets = returns.shape[1]

    # Each row is one random portfolio. Dirichlet gives positive weights summing to 1.
    weights = rng.dirichlet(np.ones(n_assets), size=n_portfolios)

    port_return = weights @ mean_daily * TRADING_DAYS
    port_var = np.einsum("ij,jk,ik->i", weights, cov_daily, weights)  # w' C w per row
    port_vol = np.sqrt(port_var * TRADING_DAYS)
    port_sharpe = (port_return - risk_free_rate) / port_vol

    result = pd.DataFrame({
        "Return": port_return,
        "Volatility": port_vol,
        "Sharpe": port_sharpe,
    })
    weights_df = pd.DataFrame(weights, columns=returns.columns)
    return pd.concat([result, weights_df], axis=1)


def best_portfolios(simulated: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Pick the minimum-volatility and maximum-Sharpe rows from a simulation."""
    min_vol = simulated.loc[simulated["Volatility"].idxmin()]
    max_sharpe = simulated.loc[simulated["Sharpe"].idxmax()]
    return min_vol, max_sharpe


# ---------------------------------------------------------------------------
# 7. Stretch goals: Value at Risk and a rebalancing backtest
# ---------------------------------------------------------------------------

def historical_var(returns: pd.DataFrame | pd.Series,
                   confidence: float = 0.95) -> pd.Series | float:
    """Historical one-day Value at Risk, as a positive loss.

    A 95% VaR of 0.02 means: on 95% of past days the loss was smaller than 2%.
    (On the worst 5% of days it was bigger.)
    """
    return -returns.quantile(1 - confidence)


def buy_and_hold_returns(returns: pd.DataFrame, weights=None) -> pd.Series:
    """Invest with starting weights once and never trade again.

    Winners grow to take up a bigger share of the portfolio over time.
    """
    if weights is None:
        weights = np.ones(returns.shape[1]) / returns.shape[1]
    wealth_each = (1 + returns).cumprod() * np.asarray(weights)
    total = wealth_each.sum(axis=1)
    # Turn the total value back into daily returns. The first day uses a start value of 1.
    previous = total.shift(1).fillna(1.0)
    return (total / previous - 1).rename("Buy and hold")


def rebalanced_returns(returns: pd.DataFrame, weights=None,
                       freq: str = "ME") -> pd.Series:
    """Reset to the target weights at the start of every period (default monthly).

    Inside each month the holdings drift like buy and hold. At each month end
    we sell some winners and buy some losers to get back to the target.
    """
    if weights is None:
        weights = np.ones(returns.shape[1]) / returns.shape[1]
    pieces = []
    for _, month in returns.groupby(pd.Grouper(freq=freq)):
        if len(month) > 0:
            pieces.append(buy_and_hold_returns(month, weights))
    return pd.concat(pieces).rename("Monthly rebalance")


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def metrics_table(returns: pd.DataFrame,
                  risk_free_rate: float = RISK_FREE_RATE) -> pd.DataFrame:
    """One row per column of `returns` with the main return and risk numbers."""
    table = pd.DataFrame({
        "Annual return": annualised_return(returns),
        "Annual volatility": annualised_volatility(returns),
        "Sharpe ratio": sharpe_ratio(returns, risk_free_rate),
        "Max drawdown": max_drawdown(returns),
        "1-day VaR 95%": historical_var(returns),
    })
    return table


def build_returns(prices: pd.DataFrame, benchmark: str = BENCHMARK):
    """Convenience helper used by the script, notebook and app.

    Returns (asset_returns, benchmark_returns, all_returns) where all_returns
    also has the equal-weight portfolio and the benchmark as extra columns.
    """
    prices = clean_prices(prices)
    rets = daily_returns(prices)
    bench = rets[benchmark] if benchmark in rets.columns else None
    assets = rets.drop(columns=[benchmark], errors="ignore")

    combined = assets.copy()
    combined["Equal-weight portfolio"] = portfolio_returns(assets)
    if bench is not None:
        combined["FTSE 100" if benchmark == "^FTSE" else benchmark] = bench
    return assets, bench, combined
