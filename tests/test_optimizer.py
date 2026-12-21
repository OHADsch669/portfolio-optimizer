"""
Checks that the portfolio math gives sensible answers.
They run automatically on every push and pull request (see .github/workflows/tests.yml).
"""
import numpy as np
import pytest

import optimizer as opt

# A small made-up market of 4 stocks, so every test knows what to expect.
MU = np.array([0.08, 0.10, 0.12, 0.15])            # expected annual returns
VOLS = np.array([0.15, 0.20, 0.25, 0.30])          # annual volatilities
CORR = np.full((4, 4), 0.3) + np.eye(4) * 0.7      # correlation 0.3 between stocks
SIGMA = np.outer(VOLS, VOLS) * CORR                # covariance matrix
RF = 0.03


def check_valid_weights(w, max_weight=1.0):
    """Every real portfolio: weights sum to 100%, nothing negative, nothing above the cap."""
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()
    assert (w <= max_weight + 1e-6).all()


def test_equal_weight():
    w = opt.equal_weight(4)
    assert np.allclose(w, 0.25)


@pytest.mark.parametrize("max_weight", [1.0, 0.4])
def test_min_variance_is_valid_and_lowest_risk(max_weight):
    w = opt.min_variance(SIGMA, max_weight)
    check_valid_weights(w, max_weight)
    # No other portfolio should be less risky than the minimum-variance one.
    assert opt.portfolio_volatility(w, SIGMA) <= opt.portfolio_volatility(opt.equal_weight(4), SIGMA) + 1e-9


@pytest.mark.parametrize("max_weight", [1.0, 0.4])
def test_max_sharpe_beats_equal_weight(max_weight):
    w = opt.max_sharpe(MU, SIGMA, RF, max_weight)
    check_valid_weights(w, max_weight)
    assert opt.sharpe_ratio(w, MU, SIGMA, RF) >= opt.sharpe_ratio(opt.equal_weight(4), MU, SIGMA, RF) - 1e-9


def test_risk_parity_splits_risk_equally():
    w = opt.risk_parity(SIGMA)
    check_valid_weights(w)
    assert np.allclose(opt.risk_contributions(w, SIGMA), 0.25, atol=1e-3)


def test_cap_too_small_is_rejected():
    # 4 stocks with at most 20% each can't add up to 100%.
    with pytest.raises(ValueError):
        opt.min_variance(SIGMA, max_weight=0.2)


def test_known_portfolio_numbers():
    # One stock only: return and risk must be exactly that stock's.
    w = np.array([1.0, 0, 0, 0])
    assert opt.portfolio_return(w, MU) == pytest.approx(0.08)
    assert opt.portfolio_volatility(w, SIGMA) == pytest.approx(0.15)
    assert opt.sharpe_ratio(w, MU, SIGMA, RF) == pytest.approx((0.08 - 0.03) / 0.15)
