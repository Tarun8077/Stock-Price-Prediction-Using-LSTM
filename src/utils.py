"""
Shared utilities: logging, reproducibility, metrics, and small helpers.
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Dict

import numpy as np

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str = "stock_predictor", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger, creating the handler only once.

    Args:
        name: Logger name (usually the module ``__name__``).
        level: Logging level.

    Returns:
        A ready-to-use :class:`logging.Logger`.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


LOGGER = get_logger()


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_global_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and (if available) TensorFlow for reproducibility.

    Args:
        seed: Integer seed value.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # imported lazily to keep utils light-weight

        tf.random.set_seed(seed)
    except Exception:  # pragma: no cover - TF is optional for some utilities
        LOGGER.debug("TensorFlow not available while seeding; continuing.")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute MAPE (%) while guarding against division by zero.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.

    Returns:
        Mean absolute percentage error expressed as a percentage.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    mask = np.abs(y_true) > 1e-8
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return a dictionary of standard regression metrics.

    Computes MAE, MSE, RMSE, MAPE and R**2.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.

    Returns:
        Mapping of metric name to value.
    """
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )

    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
    }


# --------------------------------------------------------------------------- #
# Misc helpers
# --------------------------------------------------------------------------- #
def save_dataframe(df, path: Path, index: bool = True) -> Path:
    """Persist a DataFrame to CSV, creating parent directories as needed.

    Args:
        df: The pandas DataFrame to write.
        path: Destination CSV path.
        index: Whether to write the DataFrame index.

    Returns:
        The path the file was written to.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    LOGGER.info("Saved DataFrame -> %s", path)
    return path
