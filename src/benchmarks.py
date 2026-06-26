"""
Baseline / benchmark models to compare against the LSTM.

    * Linear Regression — uses the same flattened sliding windows as the LSTM.
    * ARIMA — classic statistical time-series model from statsmodels.

Both expose predictions in *price space* so they can be compared directly with
the LSTM and with the ground-truth close prices.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import Config
from .preprocessing import DatasetSplits, Preprocessor
from .utils import get_logger, regression_metrics

LOGGER = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Linear Regression
# --------------------------------------------------------------------------- #
def run_linear_regression(
    splits: DatasetSplits, preprocessor: Preprocessor
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Fit a Linear Regression baseline on flattened windows.

    The 3-D LSTM tensors ``(samples, window, features)`` are flattened to
    ``(samples, window * features)`` so a linear model can consume them.

    Args:
        splits: Train/val/test arrays.
        preprocessor: Fitted preprocessor (for inverse scaling).

    Returns:
        Tuple ``(predictions_in_price_space, metrics)`` for the test set.
    """
    from sklearn.linear_model import LinearRegression

    LOGGER.info("Training Linear Regression baseline ...")

    def _flatten(x: np.ndarray) -> np.ndarray:
        return x.reshape(x.shape[0], -1)

    # Combine train + val for the classical baseline's training data.
    X_train = np.concatenate([_flatten(splits.X_train), _flatten(splits.X_val)])
    y_train = np.concatenate([splits.y_train, splits.y_val])

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred_t = model.predict(_flatten(splits.X_test))

    # Use the mode-aware inverse so LR is evaluated in the same price space as
    # the LSTM (window-local ratios are mapped back with the test anchors).
    y_pred = preprocessor.inverse_target(y_pred_t, splits.anchors_test)
    y_true = preprocessor.inverse_target(splits.y_test, splits.anchors_test)
    metrics = regression_metrics(y_true, y_pred)
    LOGGER.info("Linear Regression RMSE=%.4f, R2=%.4f", metrics["RMSE"], metrics["R2"])
    return y_pred, metrics


# --------------------------------------------------------------------------- #
# ARIMA
# --------------------------------------------------------------------------- #
def run_arima(
    close_prices: pd.Series,
    n_test: int,
    order: Tuple[int, int, int] = (5, 1, 0),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Fit an ARIMA model and forecast the test horizon.

    A rolling one-step-ahead forecast is used: the model is refit as each true
    observation becomes available, which is the standard, fair way to evaluate
    ARIMA on a hold-out set.

    Args:
        close_prices: Full close-price series (price space, chronological).
        n_test: Number of points at the end of the series to forecast.
        order: ARIMA ``(p, d, q)`` order.

    Returns:
        Tuple ``(predictions, metrics)`` for the test horizon.
    """
    from statsmodels.tsa.arima.model import ARIMA

    LOGGER.info("Training ARIMA%s baseline (rolling 1-step) ...", order)
    series = close_prices.astype(float).values
    train, test = series[:-n_test], series[-n_test:]

    history = list(train)
    predictions = []
    for t in range(n_test):
        try:
            model = ARIMA(history, order=order)
            fitted = model.fit()
            yhat = float(fitted.forecast()[0])
        except Exception as exc:  # numerical issues -> fall back to last value
            LOGGER.warning("ARIMA step %d failed (%s); using last observation.", t, exc)
            yhat = history[-1]
        predictions.append(yhat)
        history.append(test[t])  # walk-forward with the true value

    predictions = np.asarray(predictions)
    metrics = regression_metrics(test, predictions)
    LOGGER.info("ARIMA RMSE=%.4f, R2=%.4f", metrics["RMSE"], metrics["R2"])
    return predictions, metrics


# --------------------------------------------------------------------------- #
# Comparison table
# --------------------------------------------------------------------------- #
def build_comparison_table(metrics_by_model: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Assemble a tidy comparison table from per-model metric dictionaries.

    Args:
        metrics_by_model: Mapping of model name to its metrics dict.

    Returns:
        A DataFrame indexed by model with columns
        ``[MAE, MSE, RMSE, MAPE, R2]``, sorted by RMSE ascending.
    """
    table = pd.DataFrame(metrics_by_model).T
    column_order = ["MAE", "MSE", "RMSE", "MAPE", "R2"]
    table = table[[c for c in column_order if c in table.columns]]
    table = table.sort_values("RMSE")
    return table.round(4)
