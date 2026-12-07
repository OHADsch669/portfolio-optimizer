"""
Portfolio check-up: three plain-language insights about a portfolio the user already owns.

Each insight comes with a traffic light (green / yellow / red). The thresholds are shown to the user,
so the light is never a black box.
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

# S&P 500 sector weights (GICS), from SPY's holdings as of Nov 16, 2026 (MarketXLS).
SP500_AS_OF = "Nov 16, 2026"
SP500_SECTORS = {
    "Technology": 0.3725, "Healthcare": 0.1011, "Financials": 0.0981, "Consumer Discretionary": 0.0967,
    "Industrials": 0.0934, "Communication Services": 0.0885, "Consumer Staples": 0.0499, "Energy": 0.0245,
    "Utilities": 0.0215, "Materials": 0.0189, "Real Estate": 0.0185,
}
FUND = "Funds & other"

# yfinance and GICS use different names for the same sectors: map both to one name
_SECTOR_NAMES = {
    "Information Technology": "Technology", "Health Care": "Healthcare", "Financial Services": "Financials",
    "Consumer Cyclical": "Consumer Discretionary", "Consumer Defensive": "Consumer Staples",
    "Basic Materials": "Materials", "Other": FUND, "Benchmark": FUND, "": FUND,
}

# (green if below / above, red if beyond): see THRESHOLD_TEXT for the wording shown to the user
RISK_LIMITS = (0.25, 0.40)        # biggest single-stock share of the risk
DIVERSITY_LIMITS = (0.67, 0.5)    # effective number of stocks / actual number (calibrated on sample portfolios)
SECTOR_LIMITS = (0.10, 0.25)      # biggest overweight vs the S&P 500, in share of the portfolio

THRESHOLD_TEXT = {
    "diversity": "🟢 behaves like more than two thirds of the stocks you hold · 🟡 half to two thirds · "
                 "🔴 less than half",
    "sector": "🟢 no sector is more than 10 points above the S&P 500 · 🟡 10 to 25 points · 🔴 over 25 points",
}


def risk_limits(n: int) -> tuple[float, float]:
    """With few stocks each one is a big slice anyway, so the limits grow to stay fair."""
    return max(RISK_LIMITS[0], 1.25 / n), max(RISK_LIMITS[1], 2 / n)


def risk_threshold_text(n: int) -> str:
    g, r = risk_limits(n)
    return (f"🟢 no stock brings more than {g:.0%} of the risk · 🟡 {g:.0%} to {r:.0%} · "
            f"🔴 one stock brings over {r:.0%}")


def normalize_sector(name: str | None) -> str:
    name = (name or "").strip()
    return _SECTOR_NAMES.get(name, name)


def _light_low_is_good(value: float, limits: tuple[float, float]) -> str:
    return "green" if value < limits[0] else "yellow" if value <= limits[1] else "red"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def risk_insight(weights: pd.Series, cov: pd.DataFrame) -> dict:
    """Share of the money vs share of the risk, per stock."""
    w = weights.values
    rc = pd.Series(w * (cov.values @ w) / (w @ cov.values @ w), index=weights.index)
    ranked = rc.sort_values(ascending=False)
    top = []                                      # the few stocks that bring at least half of the risk
    for t in ranked.index[:3]:
        top.append(t)
        if ranked[top].sum() >= 0.5:
            break
    money, risk = weights[top].sum(), rc[top].sum()
    verb = "is" if len(top) == 1 else "are"
    if risk > money + 0.05:
        headline = f"{_join(top)} {verb} {money:.0%} of your money but {risk:.0%} of your risk."
    else:
        headline = f"Your risk is spread about as evenly as your money: {_join(top)} {verb} {money:.0%} of " \
                   f"your money and {risk:.0%} of your risk."
    return {"rc": rc, "light": _light_low_is_good(ranked.iloc[0], risk_limits(len(weights))), "headline": headline,
            "top_stock": ranked.index[0], "top_share": ranked.iloc[0]}


def effective_stocks(corr: pd.DataFrame) -> float:
    """How many independent bets the stocks behave like (participation ratio of the eigenvalues)."""
    lam = np.clip(np.linalg.eigvalsh(corr.values), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def cluster_order(corr: pd.DataFrame) -> list[str]:
    """Order stocks so that the ones that move together sit next to each other in the heatmap."""
    if len(corr) < 3:
        return list(corr.index)
    dist = np.clip(1 - corr.values, 0, 2)
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
    return [corr.index[i] for i in order]


def diversity_insight(corr: pd.DataFrame) -> dict:
    n = len(corr)
    n_eff = effective_stocks(corr)
    ratio = n_eff / n
    light = "green" if ratio > DIVERSITY_LIMITS[0] else "yellow" if ratio >= DIVERSITY_LIMITS[1] else "red"
    shown = max(1, round(n_eff))
    if shown >= n:
        headline = f"You hold {n} stocks, and they really do behave like {n} separate bets."
    else:
        headline = f"You hold {n} stocks, but they behave like {shown}."
    return {"n_eff": n_eff, "ratio": ratio, "light": light, "headline": headline,
            "order": cluster_order(corr)}


def sector_insight(weights: pd.Series, sectors: pd.Series) -> dict:
    """The portfolio's sector mix next to the S&P 500's."""
    mine = weights.groupby(sectors.reindex(weights.index).map(normalize_sector)).sum()
    table = pd.DataFrame({"Your portfolio": mine, "S&P 500": pd.Series(SP500_SECTORS)}).fillna(0)
    table = table[(table["Your portfolio"] > 0.0005) | (table["S&P 500"] > 0)]
    over = (table["Your portfolio"] - table["S&P 500"]).drop(FUND, errors="ignore")
    biggest = over.idxmax()
    gap = over[biggest]
    mine_pct, spx_pct = table.loc[biggest, "Your portfolio"], table.loc[biggest, "S&P 500"]
    if gap > 0.05:
        headline = f"{mine_pct:.0%} of your portfolio is in {biggest}, vs. {spx_pct:.0%} in the S&P 500."
    else:
        headline = "Your sector mix is close to the S&P 500's: no sector is far above its share."
    missing = [s for s, v in table["Your portfolio"].items() if v <= 0.0005 and s != FUND]
    return {"table": table.sort_values("S&P 500"), "light": _light_low_is_good(gap, SECTOR_LIMITS),
            "headline": headline, "sector": biggest, "gap": gap, "missing": missing,
            "fund_share": table["Your portfolio"].get(FUND, 0.0)}
