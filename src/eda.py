"""
Exploratory Data Analysis (EDA) and visualisation.

Every function saves a publication-quality figure into ``outputs/plots/`` and
returns the saved path, so the Streamlit app can render the same images it
writes to disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")  # safe non-interactive backend for servers / Streamlit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PLOTS_DIR
from .utils import get_logger

LOGGER = get_logger(__name__)

plt.rcParams.update(
    {
        "figure.figsize": (12, 6),
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
    }
)


def _save(fig: plt.Figure, name: str) -> Path:
    """Save a figure to the plots directory and close it.

    Args:
        fig: The matplotlib figure.
        name: File name (without directory).

    Returns:
        The path the figure was written to.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved plot -> %s", path)
    return path


def plot_closing_price(df: pd.DataFrame, ticker: str) -> Path:
    """Plot the closing-price trend over time."""
    fig, ax = plt.subplots()
    ax.plot(df.index, df["Close"], color="#1f77b4", linewidth=1.4)
    ax.set_title(f"{ticker} — Closing Price Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    return _save(fig, "01_closing_price.png")


def plot_daily_returns(df: pd.DataFrame, ticker: str) -> Path:
    """Plot daily percentage returns."""
    returns = df["Close"].pct_change().dropna() * 100.0
    fig, ax = plt.subplots()
    ax.plot(returns.index, returns, color="#9467bd", linewidth=0.8)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title(f"{ticker} — Daily Returns (%)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Return (%)")
    return _save(fig, "02_daily_returns.png")


def plot_moving_averages(
    df: pd.DataFrame, ticker: str, windows: Optional[List[int]] = None
) -> Path:
    """Plot the close price with several moving averages overlaid."""
    windows = windows or [20, 50, 100]
    fig, ax = plt.subplots()
    ax.plot(df.index, df["Close"], label="Close", color="black", linewidth=1.0)
    for w in windows:
        ax.plot(df.index, df["Close"].rolling(w).mean(), label=f"MA {w}", linewidth=1.2)
    ax.set_title(f"{ticker} — Moving Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    return _save(fig, "03_moving_averages.png")


def plot_volume(df: pd.DataFrame, ticker: str) -> Path:
    """Plot traded volume over time."""
    fig, ax = plt.subplots()
    ax.bar(df.index, df["Volume"], color="#2ca02c", width=1.0)
    ax.set_title(f"{ticker} — Trading Volume")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volume")
    return _save(fig, "04_volume.png")


def plot_correlation_heatmap(df: pd.DataFrame, ticker: str) -> Path:
    """Plot a correlation heatmap of the OHLCV features."""
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    # Annotate each cell with its correlation value.
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(
                j, i, f"{corr.values[i, j]:.2f}",
                ha="center", va="center",
                color="white" if abs(corr.values[i, j]) > 0.5 else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"{ticker} — Correlation Heatmap")
    return _save(fig, "05_correlation_heatmap.png")


def plot_distribution(df: pd.DataFrame, ticker: str) -> Path:
    """Plot the distribution of daily returns with a normal reference."""
    returns = df["Close"].pct_change().dropna() * 100.0
    fig, ax = plt.subplots()
    ax.hist(returns, bins=60, color="#ff7f0e", alpha=0.75, density=True)
    # Overlay a Gaussian fit for visual comparison.
    mu, sigma = returns.mean(), returns.std()
    x = np.linspace(returns.min(), returns.max(), 200)
    gaussian = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    ax.plot(x, gaussian, "k--", linewidth=1.5, label="Normal fit")
    ax.set_title(f"{ticker} — Distribution of Daily Returns")
    ax.set_xlabel("Daily Return (%)")
    ax.set_ylabel("Density")
    ax.legend()
    return _save(fig, "06_distribution.png")


def plot_rolling_volatility(df: pd.DataFrame, ticker: str, window: int = 21) -> Path:
    """Plot annualised rolling volatility of daily returns."""
    returns = df["Close"].pct_change()
    # Annualise the rolling standard deviation (~252 trading days/year).
    volatility = returns.rolling(window).std() * np.sqrt(252) * 100.0
    fig, ax = plt.subplots()
    ax.plot(volatility.index, volatility, color="#d62728", linewidth=1.2)
    ax.set_title(f"{ticker} — Rolling Volatility ({window}-day, annualised)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volatility (%)")
    return _save(fig, "07_rolling_volatility.png")


def generate_all_eda(df: pd.DataFrame, ticker: str) -> List[Path]:
    """Generate every EDA plot and return the list of saved paths.

    Args:
        df: Cleaned OHLCV DataFrame.
        ticker: Stock symbol (used in plot titles).

    Returns:
        Paths of all generated figures.
    """
    LOGGER.info("Generating EDA plots for %s ...", ticker)
    paths = [
        plot_closing_price(df, ticker),
        plot_daily_returns(df, ticker),
        plot_moving_averages(df, ticker),
        plot_volume(df, ticker),
        plot_correlation_heatmap(df, ticker),
        plot_distribution(df, ticker),
        plot_rolling_volatility(df, ticker),
    ]
    LOGGER.info("Generated %d EDA plots.", len(paths))
    return paths
