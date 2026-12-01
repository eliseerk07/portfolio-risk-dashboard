"""
run_analysis.py
===============

Runs the full analysis on the default basket, prints the results and saves
the charts to images/.

    py run_analysis.py            # download fresh data (falls back to data/prices.csv)
    py run_analysis.py --offline  # only use data/prices.csv
"""

import sys
from pathlib import Path

import pandas as pd

from src import analysis as an
from src import plots

IMAGES = Path(__file__).resolve().parent / "images"


def main(offline: bool = False) -> None:
    tickers = an.DEFAULT_TICKERS + [an.BENCHMARK]

    # 1. Data -------------------------------------------------------------
    if offline:
        prices = an.load_saved_prices().loc[an.DEFAULT_START:an.DEFAULT_END]
    else:
        prices = an.get_prices(tickers, an.DEFAULT_START, an.DEFAULT_END)
        missing = [t for t in tickers if t not in prices.columns]
        if missing:
            print("WARNING: these tickers did not download:", missing)
        an.save_prices(prices)
        print(f"Saved {prices.shape[0]} days x {prices.shape[1]} tickers to {an.DATA_FILE}")

    assets, bench, combined = an.build_returns(prices)
    print(f"Period: {combined.index[0].date()} to {combined.index[-1].date()} "
          f"({len(combined)} trading days)")
    print(f"Risk-free rate assumption: {an.RISK_FREE_RATE:.1%}\n")

    # 2-4, 7. Metrics table ------------------------------------------------
    pd.set_option("display.width", 120)
    table = an.metrics_table(combined)
    shown = table.copy()
    for col in ["Annual return", "Annual volatility", "Max drawdown", "1-day VaR 95%"]:
        shown[col] = (shown[col] * 100).map("{:.1f}%".format)
    shown["Sharpe ratio"] = shown["Sharpe ratio"].map("{:.2f}".format)
    print(shown.to_string(), "\n")

    # When did the worst falls happen?
    dd = an.drawdown_series(combined[["Equal-weight portfolio", "FTSE 100"]])
    for col in dd.columns:
        print(f"{col}: worst drawdown {dd[col].min():.1%} on {dd[col].idxmin().date()}")
    # Worst fall inside 2022 only
    dd22 = dd.loc["2022"]
    for col in dd22.columns:
        print(f"{col}: lowest point in 2022 {dd22[col].min():.1%} on {dd22[col].idxmin().date()}")
    print()

    # 5. Correlation -------------------------------------------------------
    corr = an.correlation_matrix(assets)
    pairs = corr.where(~pd.DataFrame(
        [[i >= j for j in range(len(corr))] for i in range(len(corr))],
        index=corr.index, columns=corr.columns)).stack().dropna().sort_values()
    print("Average pairwise correlation:", round(pairs.mean(), 2))
    print("Lowest pairs:\n", pairs.head(3).round(2).to_string())
    print("Highest pairs:\n", pairs.tail(3).round(2).to_string(), "\n")

    # 6. Efficient frontier ------------------------------------------------
    sims = an.simulate_portfolios(assets, n_portfolios=5000)
    min_vol, max_sharpe = an.best_portfolios(sims)
    weight_cols = list(assets.columns)
    for label, row in [("Minimum volatility", min_vol), ("Maximum Sharpe", max_sharpe)]:
        print(f"{label}: return {row['Return']:.1%}, vol {row['Volatility']:.1%}, "
              f"Sharpe {row['Sharpe']:.2f}")
        top = row[weight_cols].sort_values(ascending=False).head(4)
        print("   biggest weights:", ", ".join(f"{k} {v:.0%}" for k, v in top.items()))
    print()

    # 7. Backtest ----------------------------------------------------------
    bh = an.buy_and_hold_returns(assets)
    reb = an.rebalanced_returns(assets)
    bt = pd.concat([bh, reb], axis=1)
    print(an.metrics_table(bt).round(4).to_string(), "\n")

    # Charts ---------------------------------------------------------------
    IMAGES.mkdir(exist_ok=True)
    charts = {
        "cumulative_return.png": plots.cumulative_chart(combined["Equal-weight portfolio"], bench),
        "drawdown.png": plots.drawdown_chart(combined, highlight=["Equal-weight portfolio", "FTSE 100"]),
        "correlation.png": plots.correlation_heatmap(corr),
        "efficient_frontier.png": plots.efficient_frontier_chart(sims, assets),
        "backtest.png": plots.backtest_chart(bh, reb),
    }
    for name, fig in charts.items():
        fig.savefig(IMAGES / name, dpi=120)
    print("Charts saved to", IMAGES)


if __name__ == "__main__":
    main(offline="--offline" in sys.argv)
