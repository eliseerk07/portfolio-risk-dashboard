"""
app.py
======

Streamlit dashboard for the portfolio risk analysis.

Run it with:
    py -m streamlit run app.py
"""

from datetime import date

import pandas as pd
import streamlit as st

from src import analysis as an
from src import plots

st.set_page_config(page_title="Portfolio Risk Dashboard", layout="wide")


# ---------------------------------------------------------------------------
# Data loading (cached so changing a chart option does not re-download)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Downloading prices...", ttl=60 * 60)
def load(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    return an.get_prices(list(tickers), start, end)


@st.cache_data(show_spinner="Simulating portfolios...")
def simulate(returns: pd.DataFrame, n: int, rf: float) -> pd.DataFrame:
    return an.simulate_portfolios(returns, n_portfolios=n, risk_free_rate=rf)


def parse_tickers(text: str) -> list[str]:
    """Split a comma or space separated string into clean, unique tickers."""
    items = [t.strip().upper() for t in text.replace(",", " ").split()]
    return list(dict.fromkeys(t for t in items if t))  # keeps order, drops repeats


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.header("Settings")
ticker_text = st.sidebar.text_area(
    "Tickers (Yahoo Finance symbols)",
    value=", ".join(an.DEFAULT_TICKERS),
    help="Use the Yahoo Finance symbol, e.g. HSBA.L for HSBC in London, AAPL for Apple.",
)
benchmark = st.sidebar.text_input("Benchmark", value=an.BENCHMARK).strip().upper()
col_a, col_b = st.sidebar.columns(2)
start = col_a.date_input("Start", value=date.fromisoformat(an.DEFAULT_START),
                         min_value=date(1990, 1, 1), max_value=date.today())
end = col_b.date_input("End", value=date.fromisoformat(an.DEFAULT_END),
                       min_value=date(1990, 1, 1), max_value=date.today())
rf_percent = st.sidebar.number_input("Risk-free rate (% per year)", min_value=0.0,
                                     max_value=20.0, value=an.RISK_FREE_RATE * 100, step=0.25)
n_sims = st.sidebar.slider("Random portfolios to simulate", 500, 10000, 5000, step=500)
rf = rf_percent / 100

st.sidebar.caption("This tool analyses past risk and return. It is not financial advice.")


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

st.title("Portfolio Risk Dashboard")
st.write(
    "Return and risk of an equal-weight portfolio compared with a benchmark, "
    "using adjusted daily prices from Yahoo Finance. Past performance does not "
    "predict future results, and nothing here is a recommendation to buy or sell."
)

tickers = parse_tickers(ticker_text)

# ---- Input checks: stop early with a friendly message, never crash ----
if start >= end:
    st.error("The start date must be before the end date.")
    st.stop()
if (end - start).days < 60:
    st.warning("Please choose at least two months of data so the numbers mean something.")
    st.stop()
if len(tickers) < 2:
    st.warning("Please enter at least two tickers to build a portfolio.")
    st.stop()

try:
    prices = load(tuple(tickers + [benchmark]), str(start), str(end))
except Exception as err:  # a safety net for anything unexpected from the data source
    st.error(f"Could not load prices right now. Details: {err}")
    st.stop()

if prices.empty:
    st.error("No price data came back. Check the tickers and dates, or try again later.")
    st.stop()

failed = [t for t in tickers + [benchmark] if t not in prices.columns]
if failed:
    st.warning("No data found for: " + ", ".join(failed) + ". They are left out.")

good_assets = [t for t in tickers if t in prices.columns]
if len(good_assets) < 2:
    st.error("Fewer than two tickers have data, so there is no portfolio to analyse.")
    st.stop()

has_benchmark = benchmark in prices.columns
use_cols = good_assets + ([benchmark] if has_benchmark else [])
assets, bench, combined = an.build_returns(prices[use_cols], benchmark=benchmark)
if len(assets) < 40:
    st.error("Not enough overlapping trading days across these tickers. "
             "Try a longer date range or remove the newest listing.")
    st.stop()

bench_label = "FTSE 100" if benchmark == "^FTSE" else benchmark
st.caption(f"Data from {assets.index[0].date()} to {assets.index[-1].date()} "
           f"({len(assets)} trading days). Risk-free rate: {rf:.2%}.")

# ---- Headline numbers ----
port = combined["Equal-weight portfolio"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Portfolio annual return", f"{an.annualised_return(port):.1%}")
k2.metric("Portfolio volatility", f"{an.annualised_volatility(port):.1%}")
k3.metric("Portfolio Sharpe", f"{an.sharpe_ratio(port, rf):.2f}")
k4.metric("Portfolio max drawdown", f"{an.max_drawdown(port):.1%}")

# ---- Metrics table ----
st.subheader("Return and risk by asset")
table = an.metrics_table(combined, rf)
st.dataframe(
    table.style.format({
        "Annual return": "{:.1%}", "Annual volatility": "{:.1%}",
        "Sharpe ratio": "{:.2f}", "Max drawdown": "{:.1%}", "1-day VaR 95%": "{:.1%}",
    }),
    width="stretch",
    height=35 * (len(table) + 1) + 3,  # tall enough to show every row
)
st.caption("1-day VaR 95%: on 95% of past days the loss was smaller than this.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Cumulative return", "Drawdowns", "Correlation", "Efficient frontier", "Rebalancing"])

with tab1:
    st.pyplot(plots.cumulative_chart(port, bench, bench_label))
    if benchmark.startswith("^"):
        st.caption("Note: index symbols starting with ^ are price indices. They leave out "
                   "dividends, while the share prices here include them, so the comparison "
                   "flatters the portfolio.")

with tab2:
    highlight = ["Equal-weight portfolio"] + ([bench_label] if has_benchmark else [])
    st.pyplot(plots.drawdown_chart(combined, highlight=highlight))
    st.caption("Each line shows how far an asset sits below its own previous high.")

with tab3:
    st.pyplot(plots.correlation_heatmap(an.correlation_matrix(assets)))
    st.info(
        "Correlation runs from -1 to 1. Assets with low correlation do not tend to fall "
        "on the same days. Holding several of them smooths the ups and downs, so the "
        "portfolio is usually less volatile than the average asset inside it."
    )

with tab4:
    sims = simulate(assets, n_sims, rf)
    min_vol, max_sharpe = an.best_portfolios(sims)
    st.pyplot(plots.efficient_frontier_chart(sims, assets))
    weights = pd.DataFrame({
        "Minimum volatility": min_vol[assets.columns],
        "Maximum Sharpe": max_sharpe[assets.columns],
    })
    st.write("Weights of the two marked portfolios (based on past data only):")
    st.dataframe(weights.style.format("{:.1%}"), width="stretch")
    st.caption("Expected return here is the average daily return times 252, "
               "the usual input for mean-variance analysis.")

with tab5:
    bh = an.buy_and_hold_returns(assets)
    reb = an.rebalanced_returns(assets)
    st.pyplot(plots.backtest_chart(bh, reb))
    bt = an.metrics_table(pd.concat([bh, reb], axis=1), rf)
    st.dataframe(bt.style.format({
        "Annual return": "{:.1%}", "Annual volatility": "{:.1%}",
        "Sharpe ratio": "{:.2f}", "Max drawdown": "{:.1%}", "1-day VaR 95%": "{:.1%}",
    }), width="stretch")
    st.caption("Ignores trading costs and taxes.")
