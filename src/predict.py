"""
Prediction utilities: test-set inference and multi-step future forecasting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import Config, PLOTS_DIR, PREDICTIONS_DIR
from .preprocessing import Preprocessor
from .utils import get_logger, regression_metrics, save_dataframe

LOGGER = get_logger(__name__)


def predict_test_set(
    model, splits, preprocessor: Preprocessor
) -> Dict[str, np.ndarray]:
    """Run the model on the test set and inverse-transform to price space.

    Args:
        model: Trained Keras model.
        splits: DatasetSplits containing ``X_test`` / ``y_test``.
        preprocessor: Fitted preprocessor for inverse scaling.

    Returns:
        Dict with ``y_true`` and ``y_pred`` arrays (price space) plus the
        computed regression ``metrics``.
    """
    y_pred_t = model.predict(splits.X_test, verbose=0).ravel()
    # `inverse_target` dispatches on the normalization mode; anchors are used
    # only in window mode (ignored/None in global mode).
    y_pred = preprocessor.inverse_target(y_pred_t, splits.anchors_test)
    y_true = preprocessor.inverse_target(splits.y_test, splits.anchors_test)
    metrics = regression_metrics(y_true, y_pred)
    LOGGER.info("Test-set LSTM RMSE=%.4f, R2=%.4f", metrics["RMSE"], metrics["R2"])
    return {"y_true": y_true, "y_pred": y_pred, "metrics": metrics}


def forecast_future(
    model,
    df: pd.DataFrame,
    preprocessor: Preprocessor,
    horizon: int,
) -> pd.DataFrame:
    """Recursively forecast ``horizon`` future closing prices.

    The model predicts the next scaled close, which is appended back into the
    rolling window (other features are carried forward from the last known
    row) to predict the following step, and so on.

    Args:
        model: Trained Keras model.
        df: Cleaned OHLCV DataFrame used to seed the last window.
        preprocessor: Fitted preprocessor.
        horizon: Number of future business days to predict.

    Returns:
        DataFrame indexed by future business dates with a
        ``Predicted_Close`` column.
    """
    window = preprocessor.config.window_size
    cleaned = df[preprocessor.feature_columns].copy()
    target_idx = preprocessor.target_index

    if preprocessor.config.normalization == "window":
        future_prices = _forecast_future_window(model, cleaned, preprocessor, horizon)
    else:
        scaled = preprocessor.transform(cleaned)
        current_window = scaled[-window:].copy()  # seed with last scaled window

        future_scaled: List[float] = []
        for _ in range(horizon):
            x = current_window.reshape(1, window, current_window.shape[1])
            next_scaled = float(model.predict(x, verbose=0).ravel()[0])
            future_scaled.append(next_scaled)

            # Carry the previous row forward, overwriting only the target column.
            next_row = current_window[-1].copy()
            next_row[target_idx] = next_scaled
            current_window = np.vstack([current_window[1:], next_row])

        future_prices = preprocessor.inverse_transform_target(np.array(future_scaled))

    last_date = df.index[-1]
    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1), periods=horizon
    )
    forecast_df = pd.DataFrame(
        {"Predicted_Close": future_prices}, index=future_dates
    )
    forecast_df.index.name = "Date"
    LOGGER.info("Generated %d-day future forecast.", horizon)
    return forecast_df


def _forecast_future_window(model, cleaned, preprocessor, horizon: int) -> np.ndarray:
    """Recursively forecast prices in window-local return mode.

    Maintains a rolling buffer of raw feature rows. Each step divides the
    buffer by its last row to form a scale-free window, predicts the next-step
    ratio, and reconstructs the next raw row (price features tracked to the new
    close; other features carried forward).

    Args:
        model: Trained Keras model.
        cleaned: Cleaned feature DataFrame (model features only).
        preprocessor: Fitted preprocessor.
        horizon: Number of steps to forecast.

    Returns:
        Array of forecast prices (length ``horizon``).
    """
    window = preprocessor.config.window_size
    target_idx = preprocessor.target_index
    eps = 1e-8
    buffer = cleaned.values[-window:].astype(float).copy()
    price_like = {"Open", "High", "Low", "Close"}

    future_prices: List[float] = []
    for _ in range(horizon):
        anchor_row = buffer[-1] + eps
        x = (buffer / anchor_row).reshape(1, window, buffer.shape[1])
        ratio = float(model.predict(x, verbose=0).ravel()[0])
        next_close = ratio * buffer[-1, target_idx]
        future_prices.append(next_close)

        next_row = buffer[-1].copy()
        for j, col in enumerate(preprocessor.feature_columns):
            # Track price-like columns to the new close; carry others forward.
            next_row[j] = next_close if col in price_like else buffer[-1, j]
        buffer = np.vstack([buffer[1:], next_row])

    return np.asarray(future_prices)


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: pd.DatetimeIndex,
    ticker: str,
) -> Path:
    """Plot actual vs predicted close prices on the test set."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dates, y_true, label="Actual", color="black", linewidth=1.4)
    ax.plot(dates, y_pred, label="Predicted (LSTM)", color="#1f77b4", linewidth=1.4)
    ax.set_title(f"{ticker} — Actual vs Predicted (Test Set)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.legend()
    ax.grid(alpha=0.3)
    path = PLOTS_DIR / "09_actual_vs_predicted.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    LOGGER.info("Saved actual-vs-predicted -> %s", path)
    return path


def plot_future_forecast(
    history_close: pd.Series,
    forecast_df: pd.DataFrame,
    ticker: str,
    horizon: int,
) -> Path:
    """Plot recent history together with the future forecast."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    recent = history_close.iloc[-120:]  # show ~6 months of context
    ax.plot(recent.index, recent.values, label="History", color="black", linewidth=1.3)
    ax.plot(
        forecast_df.index,
        forecast_df["Predicted_Close"],
        label=f"{horizon}-Day Forecast",
        color="#d62728",
        linewidth=1.6,
        marker="o",
        markersize=3,
    )
    ax.axvline(history_close.index[-1], color="gray", linestyle="--", linewidth=0.9)
    ax.set_title(f"{ticker} — {horizon}-Day Future Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.legend()
    ax.grid(alpha=0.3)
    path = PLOTS_DIR / f"10_future_forecast_{horizon}d.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    LOGGER.info("Saved %d-day forecast plot -> %s", horizon, path)
    return path


def save_predictions_csv(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: pd.DatetimeIndex,
    ticker: str,
) -> Path:
    """Persist test-set predictions to ``outputs/predictions/``."""
    df = pd.DataFrame(
        {"Date": dates, "Actual_Close": y_true, "Predicted_Close": y_pred}
    ).set_index("Date")
    path = PREDICTIONS_DIR / f"{ticker}_test_predictions.csv"
    return save_dataframe(df, path)
