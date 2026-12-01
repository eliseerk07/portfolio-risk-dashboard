"""
plots.py
========

Chart functions shared by the script, the notebook and the Streamlit app.
Each function returns a matplotlib Figure so the caller decides whether to
show it, save it, or pass it to Streamlit.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # draw without needing a window (works on servers too)

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

from src import analysis as an

PORTFOLIO_COLOUR = "#1f4e79"
BENCHMARK_COLOUR = "#999999"


def _percent_axis(ax, axis="y"):
    """Show an axis as percentages (0.25 -> 25%)."""
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(mtick.PercentFormatter(1.0))


def cumulative_chart(portfolio: pd.Series, benchmark: pd.Series | None,
                     benchmark_label: str = "FTSE 100"):
    """Growth of the equal-weight portfolio against the benchmark."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(an.cumulative_returns(portfolio), color=PORTFOLIO_COLOUR,
            linewidth=2, label="Equal-weight portfolio")
    if benchmark is not None:
        ax.plot(an.cumulative_returns(benchmark), color=BENCHMARK_COLOUR,
                linewidth=2, label=benchmark_label)
    ax.axhline(0, color="black", linewidth=0.8)
    _percent_axis(ax)
    ax.set_title("Cumulative return")
    ax.set_ylabel("Total return since start")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def drawdown_chart(returns: pd.DataFrame, highlight: list[str] | None = None):
    """Drawdown over time. Highlighted lines are drawn thick; the rest thin."""
    highlight = highlight or []
    dd = an.drawdown_series(returns)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for col in dd.columns:
        if col in highlight:
            colour = PORTFOLIO_COLOUR if "portfolio" in col.lower() else BENCHMARK_COLOUR
            ax.plot(dd[col], linewidth=2.2, color=colour, label=col, zorder=3)
        else:
            ax.plot(dd[col], linewidth=0.8, alpha=0.45, label=col)
    _percent_axis(ax)
    ax.set_title("Drawdown: fall from the previous peak")
    ax.set_ylabel("Below previous high")
    ax.legend(loc="lower left", ncol=4, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def correlation_heatmap(corr: pd.DataFrame):
    """Heatmap of the correlation matrix with the numbers written in."""
    size = max(6, 0.7 * len(corr) + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation of daily returns")
    fig.tight_layout()
    return fig


def efficient_frontier_chart(simulated: pd.DataFrame, asset_returns: pd.DataFrame | None = None):
    """Scatter of random portfolios coloured by Sharpe, with the best two marked."""
    min_vol, max_sharpe = an.best_portfolios(simulated)
    fig, ax = plt.subplots(figsize=(10, 6))
    points = ax.scatter(simulated["Volatility"], simulated["Return"],
                        c=simulated["Sharpe"], cmap="viridis", s=6, alpha=0.7)
    fig.colorbar(points, ax=ax, label="Sharpe ratio")
    ax.scatter(min_vol["Volatility"], min_vol["Return"], marker="*", s=350,
               color="#2ca02c", edgecolor="black", label="Minimum volatility", zorder=3)
    ax.scatter(max_sharpe["Volatility"], max_sharpe["Return"], marker="*", s=350,
               color="#d62728", edgecolor="black", label="Maximum Sharpe", zorder=3)

    # Show where each single asset sits, for reference.
    if asset_returns is not None:
        vol = asset_returns.std() * (an.TRADING_DAYS ** 0.5)
        ret = asset_returns.mean() * an.TRADING_DAYS
        ax.scatter(vol, ret, marker="x", color="black", s=30, label="Single assets")
        for name in asset_returns.columns:
            ax.annotate(name, (vol[name], ret[name]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")

    _percent_axis(ax, "x")
    _percent_axis(ax, "y")
    ax.set_xlabel("Annual volatility")
    ax.set_ylabel("Expected annual return")
    ax.set_title(f"{len(simulated):,} random portfolios and the efficient frontier")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def backtest_chart(buy_hold: pd.Series, rebalanced: pd.Series):
    """Buy and hold versus monthly rebalancing."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(an.cumulative_returns(buy_hold), label="Buy and hold", linewidth=2)
    ax.plot(an.cumulative_returns(rebalanced), label="Monthly rebalance", linewidth=2)
    _percent_axis(ax)
    ax.set_title("Equal weight: buy and hold vs monthly rebalancing")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
