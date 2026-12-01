"""
Tests for the maths in src/analysis.py.

Each test uses a tiny made-up price series where we can work out the
right answer by hand. Run them with:  py -m pytest
"""

import numpy as np
import pandas as pd
import pytest

from src import analysis as an


def make_prices(values, name="A"):
    """Turn a list of numbers into a price Series with business-day dates."""
    dates = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.Series(values, index=dates, name=name, dtype=float)


# ---------------------------------------------------------------- returns

def test_daily_returns_simple_case():
    # 100 -> 110 is +10%, 110 -> 99 is -10%
    prices = make_prices([100, 110, 99])
    rets = an.daily_returns(prices)
    assert list(rets.round(10)) == [0.10, -0.10]


def test_annualised_return_constant_growth():
    # If the price grows by exactly r every day for 252 days,
    # one year's growth is (1 + r) ** 252.
    r = 0.001
    rets = pd.Series([r] * 252)
    expected = (1 + r) ** 252 - 1
    assert an.annualised_return(rets) == pytest.approx(expected)


def test_annualised_return_two_years_of_doubling():
    # Doubling over two years (504 days) is sqrt(2) - 1 per year, about 41.4%.
    daily = 2 ** (1 / 504) - 1
    rets = pd.Series([daily] * 504)
    assert an.annualised_return(rets) == pytest.approx(np.sqrt(2) - 1)


def test_volatility_of_flat_series_is_zero():
    rets = pd.Series([0.01] * 50)
    assert an.annualised_volatility(rets) == pytest.approx(0.0)


def test_annualised_volatility_scaling():
    # Alternating +1% and -1%: daily std is known, annual = daily * sqrt(252)
    rets = pd.Series([0.01, -0.01] * 50)
    expected = rets.std() * np.sqrt(252)
    assert an.annualised_volatility(rets) == pytest.approx(expected)


# ----------------------------------------------------------------- Sharpe

def test_sharpe_ratio_matches_formula():
    rng = np.random.default_rng(0)
    rets = pd.Series(rng.normal(0.0005, 0.01, 500))
    rf = 0.02
    expected = (an.annualised_return(rets) - rf) / an.annualised_volatility(rets)
    assert an.sharpe_ratio(rets, rf) == pytest.approx(expected)


def test_sharpe_ratio_negative_when_return_below_risk_free():
    # Price that does not move up at all but wiggles: return ~0, below a 5% risk-free rate.
    rets = pd.Series([0.01, -0.01 / 1.01] * 100)  # each pair brings price back exactly
    assert an.annualised_return(rets) == pytest.approx(0.0, abs=1e-12)
    assert an.sharpe_ratio(rets, 0.05) < 0


# --------------------------------------------------------------- drawdown

def test_max_drawdown_known_answer():
    # Peak 120, trough 60 -> 50% fall. Later recovery does not change it.
    prices = make_prices([100, 120, 90, 60, 130])
    rets = an.daily_returns(prices)
    assert an.max_drawdown(rets) == pytest.approx(-0.5)


def test_drawdown_zero_when_price_only_rises():
    prices = make_prices([100, 101, 105, 110])
    rets = an.daily_returns(prices)
    assert an.max_drawdown(rets) == pytest.approx(0.0)


def test_drawdown_counts_fall_on_first_day():
    # Falls straight from the starting price of 100 to 80: a 20% drawdown.
    prices = make_prices([100, 80, 90])
    rets = an.daily_returns(prices)
    assert an.max_drawdown(rets) == pytest.approx(-0.2)


# ------------------------------------------------------- portfolio + extras

def test_equal_weight_portfolio_is_average():
    rets = pd.DataFrame({"A": [0.02, 0.00], "B": [0.00, -0.04]})
    port = an.portfolio_returns(rets)
    assert list(port.round(10)) == [0.01, -0.02]


def test_buy_and_hold_matches_final_value():
    # A doubles, B stays flat. Start 50/50, so the end value is 0.5*2 + 0.5*1 = 1.5
    prices = pd.DataFrame({"A": [100, 150, 200], "B": [100, 100, 100]},
                          index=pd.bdate_range("2024-01-01", periods=3), dtype=float)
    rets = an.daily_returns(prices)
    bh = an.buy_and_hold_returns(rets)
    assert (1 + bh).prod() == pytest.approx(1.5)


def test_historical_var_simple():
    # 100 returns from -0.50 to +0.49 in steps of 0.01; the 5th percentile is about -0.45
    rets = pd.Series(np.arange(-50, 50) / 100)
    assert an.historical_var(rets, 0.95) == pytest.approx(-rets.quantile(0.05))
    assert an.historical_var(rets, 0.95) > 0


def test_simulated_weights_sum_to_one():
    rng = np.random.default_rng(1)
    rets = pd.DataFrame(rng.normal(0, 0.01, (300, 3)), columns=["A", "B", "C"])
    sims = an.simulate_portfolios(rets, n_portfolios=200)
    assert len(sims) == 200
    assert np.allclose(sims[["A", "B", "C"]].sum(axis=1), 1.0)
    assert (sims[["A", "B", "C"]] >= 0).all().all()
