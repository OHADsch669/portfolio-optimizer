"""Checks for the backtest performance metrics."""
import numpy as np
import pandas as pd
import pytest

import backtest


def test_metrics_on_steady_growth():
    # 252 trading days, each +0.1%, risk-free 0: one year of steady growth, no losses.
    days = pd.bdate_range("2024-01-01", periods=252)
    r = pd.Series(0.001, index=days)
    rf = pd.Series(0.0, index=days)
    m = backtest.metrics(r, rf)
    assert m["final_value"] == pytest.approx(1.001 ** 252)
    assert m["cagr"] == pytest.approx(1.001 ** 252 - 1)
    assert m["max_drawdown"] == pytest.approx(0.0)


def test_max_drawdown_after_a_drop():
    # +10%, then -20%: the worst fall from a peak is 20%.
    days = pd.bdate_range("2024-01-01", periods=2)
    r = pd.Series([0.10, -0.20], index=days)
    m = backtest.metrics(r, pd.Series(0.0, index=days))
    assert m["max_drawdown"] == pytest.approx(-0.20)
