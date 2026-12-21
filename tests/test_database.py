"""Checks that the price database the app reads is present and complete."""
import sqlite3

import stats


def test_database_has_prices():
    with sqlite3.connect(stats.DB_PATH) as conn:
        tickers = stats.get_stock_tickers(conn)
        rows = conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
        prices = stats.load_prices(conn, tickers)
    assert len(tickers) >= 10
    assert rows > 10_000
    # Prices must be positive (a zero or negative price means bad data).
    assert (prices.dropna() > 0).all().all()
