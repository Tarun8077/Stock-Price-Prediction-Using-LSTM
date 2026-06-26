"""
Live data collection from Yahoo Finance via the ``yfinance`` library.

This module is responsible solely for *fetching* and *caching* raw data;
cleaning and feature engineering happen in :mod:`src.preprocessing`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .config import DATA_DIR
from .utils import get_logger

LOGGER = get_logger(__name__)


class DataLoadError(RuntimeError):
    """Raised when stock data cannot be retrieved or is empty."""


def _cache_path(ticker: str, start: str, end: str) -> Path:
    """Build a deterministic cache file path for a given query."""
    safe_ticker = ticker.replace(".", "_").replace("/", "_").upper()
    return DATA_DIR / f"{safe_ticker}_{start}_{end}.csv"


def fetch_stock_data(
    ticker: str,
    start_date: str,
    end_date: str,
    use_cache: bool = True,
    save: bool = True,
) -> pd.DataFrame:
    """Fetch historical OHLCV data for a ticker from Yahoo Finance.

    Args:
        ticker: Stock symbol (e.g. ``AAPL``, ``RELIANCE.NS``).
        start_date: Inclusive start date (``YYYY-MM-DD``).
        end_date: Inclusive end date (``YYYY-MM-DD``).
        use_cache: If ``True``, reuse a previously downloaded CSV when present.
        save: If ``True``, persist freshly downloaded data to ``data/``.

    Returns:
        A DataFrame indexed by date with columns
        ``[Open, High, Low, Close, Volume]``.

    Raises:
        DataLoadError: If the download fails or returns no rows.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(ticker, start_date, end_date)

    if use_cache and cache_file.exists():
        LOGGER.info("Loading cached data for %s from %s", ticker, cache_file)
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        if not df.empty:
            return _standardise_columns(df)
        LOGGER.warning("Cache for %s was empty; re-downloading.", ticker)

    LOGGER.info("Downloading %s from %s to %s ...", ticker, start_date, end_date)
    try:
        import yfinance as yf

        raw = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True,
        )
    except Exception as exc:  # network / library errors
        raise DataLoadError(f"Failed to download '{ticker}': {exc}") from exc

    if raw is None or raw.empty:
        raise DataLoadError(
            f"No data returned for '{ticker}' between {start_date} and {end_date}. "
            "Check the ticker symbol and date range."
        )

    df = _standardise_columns(raw)

    if save:
        df.to_csv(cache_file)
        LOGGER.info("Cached %d rows -> %s", len(df), cache_file)

    return df


def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten/validate columns and ensure a clean OHLCV frame.

    ``yfinance`` can return a MultiIndex column frame (when given a list of
    tickers) or include an ``Adj Close`` column. We normalise both cases to a
    flat ``[Open, High, Low, Close, Volume]`` schema.

    Args:
        df: Raw frame from yfinance or a cached CSV.

    Returns:
        A standardised DataFrame.

    Raises:
        DataLoadError: If essential columns are missing.
    """
    df = df.copy()

    # Flatten a possible MultiIndex (e.g. ('Close', 'AAPL') -> 'Close').
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    # Normalise column names to title case for consistency.
    df.columns = [str(c).strip().title() for c in df.columns]

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataLoadError(f"Downloaded data is missing columns: {missing}")

    df = df[required]
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    return df.sort_index()


def load_from_csv(path: str | Path) -> pd.DataFrame:
    """Load a previously saved OHLCV CSV from disk.

    Args:
        path: Path to a CSV produced by :func:`fetch_stock_data`.

    Returns:
        A standardised OHLCV DataFrame.
    """
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return _standardise_columns(df)
