# Portfolio Risk Dashboard

A Python project that looks at return and risk for a small basket of UK shares and a gilt fund, the way a portfolio analyst would. It comes with a Streamlit app where you can pick your own tickers and dates.

This is a risk analysis project. It does not tell anyone what to buy or sell.

![Screenshot of the Streamlit app](images/app_screenshot.png)

## What it does

It downloads daily prices from Yahoo Finance and works out, for each asset and for an equal-weight portfolio:

- daily returns, annual return and annual volatility
- the Sharpe ratio
- the maximum drawdown (the worst fall from a high point)
- historical 1-day Value at Risk at 95%
- a correlation matrix
- 5,000 random portfolio weightings, plotted as an efficient frontier with the minimum-volatility and maximum-Sharpe portfolios marked
- a backtest of monthly rebalancing against buy and hold

The default basket is eight FTSE 100 shares from different sectors (HSBA.L, SHEL.L, AZN.L, ULVR.L, BP.L, GSK.L, RIO.L, LSEG.L) and one bond fund, the iShares Core UK Gilts ETF (IGLT.L). The benchmark is the FTSE 100 index (^FTSE). The period is 2 January 2020 to 31 December 2024. I picked it so the COVID crash and the 2022 sell-off are both in the data.

## Main findings

These numbers come from running `run_analysis.py` on the saved data. The risk-free rate is 2.5% a year.

| | Annual return | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Equal-weight portfolio | 3.4% | 15.8% | 0.06 | -27.1% |
| FTSE 100 (price index) | 1.3% | 17.4% | -0.07 | -34.9% |

**Diversification lowered risk a lot.** The average share in the basket had a volatility of about 28% a year. The equal-weight portfolio had 15.8%. Its worst fall was 27.1%, compared with 61% for BP and Shell and 52% for HSBC.

**One event did most of the damage.** The portfolio hit its lowest point on 18 March 2020 and the FTSE 100 on 23 March 2020. In 2022 the portfolio's worst point was only 8.4% below its high.

**Bonds were not a safe place in this period.** The gilt ETF lost 4.5% a year and fell 35.5% from its peak by September 2022, as interest rates went up. It still helped the portfolio, because it had almost no link to the shares. Its correlations ran from -0.19 with HSBC to 0.07 with AstraZeneca.

**Some pairs barely diversify each other.** BP and Shell had a correlation of 0.91. The average correlation across all pairs was 0.21.

**The "best" portfolios are hindsight.** The maximum-Sharpe portfolio from the simulation put about half its weight in LSEG and 29% in HSBC, the two strongest performers. The minimum-volatility portfolio was 63% gilts. Both just describe what already happened.

**Rebalancing helped a little.** Resetting to equal weights every month gave 2.8% a year against 1.4% for buy and hold, before trading costs.

A fair warning about the benchmark: ^FTSE does not include dividends, but the share prices here do. FTSE 100 companies usually pay out a few percent a year in dividends. So the portfolio's higher return than the index is mostly dividends, not a real win. The volatility and drawdown comparisons are still fair.

## How to run it

You need Python 3.10 or newer. On Windows, use `py` if `python` is not found.

```bash
git clone https://github.com/eliseerk07/portfolio-risk-dashboard.git
cd portfolio-risk-dashboard
py -m venv .venv
.venv\Scripts\activate        # on Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Run the analysis and save the charts to `images/`:

```bash
py run_analysis.py            # downloads fresh data
py run_analysis.py --offline  # uses data/prices.csv only
```

Start the app:

```bash
py -m streamlit run app.py
```

Run the tests:

```bash
py -m pytest
```

There is also a step by step notebook in `notebooks/portfolio_risk_walkthrough.ipynb`. It runs in Jupyter or Google Colab.

## Project layout

```
app.py                  Streamlit dashboard
run_analysis.py         runs everything and prints the results
src/analysis.py         all the maths, in small commented functions
src/plots.py            the charts
tests/test_analysis.py  pytest tests on small made-up price series
notebooks/              walkthrough notebook
data/prices.csv         saved prices so it works offline
images/                 charts and the app screenshot
```

## Limitations

- **Past performance.** Everything here is measured on 2020 to 2024. It says nothing reliable about the future.
- **Survivorship bias.** I chose companies that are in the FTSE 100 today. Companies that shrank or left the index are not included, which makes the past look better than it was.
- **Adjusted prices.** Yahoo's adjusted prices assume dividends were reinvested and that the data is correct. I have not checked them against another source. The FTSE 100 benchmark is a price index without dividends, as noted above.
- **Risk-free rate.** I used a flat 2.5% a year, which is close to the average UK Bank Rate over the period. The real rate went from 0.1% to above 5%. A different choice changes every Sharpe ratio.
- **Efficient frontier.** It uses past average returns and correlations, which change over time. The weights it finds are very sensitive to the period chosen.
- **No costs.** Trading costs, taxes and currency effects are ignored.

## Not financial advice

This project is for learning and for showing analysis skills. It is not financial advice, and nothing in it is a recommendation to buy, sell or hold any investment.

## License

MIT. See [LICENSE](LICENSE).
