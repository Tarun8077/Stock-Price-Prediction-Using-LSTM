"""
Model evaluation diagnostics and plots.

Generates:
    * Residual plot
    * Prediction error (over time) plot
    * Error distribution
    * Learning curve (val loss vs epochs)
    * Benchmark comparison bar chart
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PLOTS_DIR, PREDICTIONS_DIR
from .utils import get_logger, save_dataframe

LOGGER = get_logger(__name__)


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, ticker: str) -> Path:
    """Plot residuals (actual - predicted) vs predicted values."""
    residuals = np.asarray(y_true).ravel() - np.asarray(y_pred).ravel()
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(y_pred, residuals, s=10, alpha=0.5, color="#1f77b4")
    ax.axhline(0, color="red", linewidth=1.2)
    ax.set_title(f"{ticker} — Residual Plot")
    ax.set_xlabel("Predicted Close Price")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.grid(alpha=0.3)
    return _save(fig, "11_residuals.png")


def plot_prediction_error(
    y_true: np.ndarray, y_pred: np.ndarray, dates: pd.DatetimeIndex, ticker: str
) -> Path:
    """Plot the prediction error over time."""
    error = np.asarray(y_true).ravel() - np.asarray(y_pred).ravel()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dates, error, color="#9467bd", linewidth=1.0)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.fill_between(dates, error, 0, alpha=0.2, color="#9467bd")
    ax.set_title(f"{ticker} — Prediction Error Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Error (Actual - Predicted)")
    ax.grid(alpha=0.3)
    return _save(fig, "12_prediction_error.png")


def plot_error_distribution(y_true: np.ndarray, y_pred: np.ndarray, ticker: str) -> Path:
    """Plot the histogram of prediction errors."""
    error = np.asarray(y_true).ravel() - np.asarray(y_pred).ravel()
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.hist(error, bins=50, color="#ff7f0e", alpha=0.8)
    ax.axvline(error.mean(), color="red", linestyle="--", label=f"Mean={error.mean():.2f}")
    ax.set_title(f"{ticker} — Prediction Error Distribution")
    ax.set_xlabel("Error")
    ax.set_ylabel("Frequency")
    ax.legend()
    return _save(fig, "13_error_distribution.png")


def plot_learning_curve(history, ticker: str) -> Path:
    """Plot the validation MAE learning curve across epochs.

    Args:
        history: Keras History object.
        ticker: Ticker for the title.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(11, 6))
    hist = history.history
    if "mae" in hist:
        ax.plot(hist["mae"], label="Train MAE", linewidth=1.5)
    if "val_mae" in hist:
        ax.plot(hist["val_mae"], label="Validation MAE", linewidth=1.5)
    ax.set_title(f"{ticker} — Learning Curve (MAE)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Absolute Error")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, "14_learning_curve.png")


def plot_model_comparison(comparison: pd.DataFrame, ticker: str) -> Path:
    """Plot a grouped bar chart comparing model RMSE / MAE / MAPE."""
    metrics_to_plot = [m for m in ["RMSE", "MAE", "MAPE"] if m in comparison.columns]
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(comparison.index))
    width = 0.8 / max(len(metrics_to_plot), 1)
    for i, metric in enumerate(metrics_to_plot):
        ax.bar(x + i * width, comparison[metric].values, width, label=metric)
    ax.set_xticks(x + width * (len(metrics_to_plot) - 1) / 2)
    ax.set_xticklabels(comparison.index)
    ax.set_title(f"{ticker} — Model Comparison (lower is better)")
    ax.set_ylabel("Error Metric")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, "15_model_comparison.png")


def save_comparison_table(comparison: pd.DataFrame, ticker: str) -> Path:
    """Persist the benchmark comparison table to CSV."""
    path = PREDICTIONS_DIR / f"{ticker}_model_comparison.csv"
    return save_dataframe(comparison, path)


def _save(fig: plt.Figure, name: str) -> Path:
    """Save and close a figure (internal helper)."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    LOGGER.info("Saved plot -> %s", path)
    return path
