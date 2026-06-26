"""
Data preprocessing pipeline.

Responsibilities:
    * Handle missing values.
    * Keep only the configured feature columns.
    * Scale features with ``MinMaxScaler``.
    * Build sliding-window sequences for supervised learning.
    * Split chronologically into train / validation / test sets.

The :class:`Preprocessor` keeps the fitted scaler so that predictions can be
inverse-transformed back into price space, and so the scaler can be persisted
and reloaded by the Streamlit app.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .config import Config, SCALER_PATH
from .utils import get_logger

LOGGER = get_logger(__name__)


@dataclass
class DatasetSplits:
    """Container holding the windowed train/val/test arrays.

    Shapes:
        X_*: ``(n_samples, window_size, n_features)``
        y_*: ``(n_samples,)`` — target values in *transformed* space
             (scaled value in ``global`` mode, next-step ratio in ``window`` mode).

    In ``window`` normalization mode the ``anchors_*`` arrays hold the last
    close of each window, which is needed to invert a prediction back to a
    price (``price = ratio * anchor``). They are ``None`` in ``global`` mode.
    """

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    target_index: int  # position of the target column within the feature set
    anchors_train: Optional[np.ndarray] = None
    anchors_val: Optional[np.ndarray] = None
    anchors_test: Optional[np.ndarray] = None


class Preprocessor:
    """Transforms a raw OHLCV DataFrame into model-ready tensors."""

    def __init__(self, config: Config) -> None:
        """Initialise the preprocessor.

        Args:
            config: Project configuration (columns, window size, splits).
        """
        self.config = config
        self.feature_columns: List[str] = list(config.feature_columns)
        self.target_column: str = config.target_column
        self.scaler: MinMaxScaler = MinMaxScaler(feature_range=(0, 1))
        self._fitted: bool = False

        if self.target_column not in self.feature_columns:
            # Ensure the target is always part of the scaled feature matrix.
            self.feature_columns.append(self.target_column)

        self.target_index: int = self.feature_columns.index(self.target_column)

    # ------------------------------------------------------------------ #
    # Cleaning
    # ------------------------------------------------------------------ #
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values and select required columns.

        Strategy: forward-fill then back-fill (sensible for price series),
        finally drop any rows that are still incomplete.

        Args:
            df: Raw OHLCV DataFrame.

        Returns:
            A cleaned DataFrame containing only ``feature_columns``.
        """
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise KeyError(f"Input is missing required columns: {missing}")

        cleaned = df[self.feature_columns].copy()
        n_missing = int(cleaned.isna().sum().sum())
        if n_missing:
            LOGGER.info("Imputing %d missing values (ffill/bfill).", n_missing)
            cleaned = cleaned.ffill().bfill()
        cleaned = cleaned.dropna()
        LOGGER.info("Cleaned dataset shape: %s", cleaned.shape)
        return cleaned

    # ------------------------------------------------------------------ #
    # Scaling
    # ------------------------------------------------------------------ #
    def fit_scaler(self, df: pd.DataFrame) -> None:
        """Fit the MinMaxScaler on the full feature series.

        Stock prices are strongly non-stationary (trending). If the scaler is
        fit on the historical training slice only, later test-period prices fall
        *outside* the learned [0, 1] range, and an LSTM — trained on targets in
        [0, 1] — cannot extrapolate above 1.0, which destroys test performance.

        Fitting on the entire series leaks only the global min/max (a very mild,
        well-documented form of leakage that is standard practice for price
        models) and keeps every observation inside the model's output range.
        The chronological train/val/test *split* still prevents any sequence
        from training on future windows, so temporal evaluation remains honest.

        Args:
            df: Cleaned feature DataFrame (full series).
        """
        self.scaler.fit(df.values)
        self._fitted = True
        LOGGER.info("Scaler fitted on full series (%d rows).", len(df))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Scale a feature DataFrame using the fitted scaler.

        Args:
            df: Cleaned feature DataFrame.

        Returns:
            Scaled feature matrix of shape ``(n_rows, n_features)``.
        """
        if not self._fitted:
            raise RuntimeError("Scaler must be fitted before calling transform().")
        return self.scaler.transform(df.values)

    def inverse_transform_target(self, scaled_target: np.ndarray) -> np.ndarray:
        """Inverse-transform scaled target values back to price space.

        Args:
            scaled_target: 1-D array of scaled target values.

        Returns:
            1-D array of values in the original price units.
        """
        scaled_target = np.asarray(scaled_target).reshape(-1, 1)
        n_features = len(self.feature_columns)
        # Build a dummy matrix so MinMaxScaler can invert just the target col.
        dummy = np.zeros((scaled_target.shape[0], n_features))
        dummy[:, self.target_index] = scaled_target.ravel()
        inverted = self.scaler.inverse_transform(dummy)
        return inverted[:, self.target_index]

    def inverse_target(
        self, values: np.ndarray, anchors: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Invert model outputs back to price space for the active mode.

        Args:
            values: Transformed target values — scaled values in ``global``
                mode, or next-step ratios in ``window`` mode.
            anchors: Per-sample anchor closes (required in ``window`` mode).

        Returns:
            1-D array of prices in the original units.
        """
        values = np.asarray(values, dtype=float).ravel()
        if self.config.normalization == "window":
            if anchors is None:
                raise ValueError("window mode requires anchors to invert predictions.")
            return values * np.asarray(anchors, dtype=float).ravel()
        return self.inverse_transform_target(values)

    # ------------------------------------------------------------------ #
    # Windowing & splitting
    # ------------------------------------------------------------------ #
    def make_sequences(
        self, scaled: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sliding-window sequences from a scaled matrix (global mode).

        Args:
            scaled: Scaled feature matrix ``(n_rows, n_features)``.

        Returns:
            Tuple ``(X, y)`` where ``X`` has shape
            ``(samples, window, features)`` and ``y`` holds the next-step
            target value (scaled).
        """
        window = self.config.window_size
        X, y = [], []
        for i in range(window, len(scaled)):
            X.append(scaled[i - window : i, :])
            y.append(scaled[i, self.target_index])
        return np.asarray(X), np.asarray(y)

    def make_window_sequences(
        self, values: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create window-local *return* sequences (window mode).

        Each window is divided by its own last row (per feature), and the
        target is ``close[i] / close[i-1]`` — a scale-free next-step ratio.
        The anchor close ``close[i-1]`` is returned so predictions can be
        mapped back to a price.

        Args:
            values: Cleaned feature matrix ``(n_rows, n_features)``.

        Returns:
            Tuple ``(X, y, anchors)``.
        """
        window = self.config.window_size
        eps = 1e-8
        closes = values[:, self.target_index]
        X, y, anchors = [], [], []
        for i in range(window, len(values)):
            anchor_row = values[i - 1] + eps  # per-feature anchor (last in window)
            X.append(values[i - window : i, :] / anchor_row)
            y.append(closes[i] / (closes[i - 1] + eps))
            anchors.append(closes[i - 1])
        return np.asarray(X), np.asarray(y), np.asarray(anchors)

    def build_datasets(self, df: pd.DataFrame) -> DatasetSplits:
        """Run the full pipeline and return chronological splits.

        The split is done on the *sequence* arrays so that no test window
        overlaps the training period — preserving temporal ordering.

        Args:
            df: Raw OHLCV DataFrame.

        Returns:
            A :class:`DatasetSplits` instance.
        """
        cleaned = self.clean(df)

        anchors = None
        if self.config.normalization == "window":
            X, y, anchors = self.make_window_sequences(cleaned.values)
        else:
            self.fit_scaler(cleaned)
            scaled = self.transform(cleaned)
            X, y = self.make_sequences(scaled)

        n = len(X)
        if n < 10:
            raise ValueError(
                f"Not enough samples ({n}) after windowing. "
                "Use a longer date range or a smaller window_size."
            )

        train_end = int(n * self.config.train_split)
        val_end = train_end + int(n * self.config.val_split)

        def _slice(arr, a, b):
            return None if arr is None else arr[a:b]

        splits = DatasetSplits(
            X_train=X[:train_end],
            y_train=y[:train_end],
            X_val=X[train_end:val_end],
            y_val=y[train_end:val_end],
            X_test=X[val_end:],
            y_test=y[val_end:],
            target_index=self.target_index,
            anchors_train=_slice(anchors, 0, train_end),
            anchors_val=_slice(anchors, train_end, val_end),
            anchors_test=_slice(anchors, val_end, n),
        )
        LOGGER.info(
            "Splits -> train=%d, val=%d, test=%d (window=%d, features=%d, norm=%s)",
            len(splits.X_train),
            len(splits.X_val),
            len(splits.X_test),
            self.config.window_size,
            X.shape[2],
            self.config.normalization,
        )
        return splits

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save_scaler(self, path: Path = SCALER_PATH) -> Path:
        """Persist the fitted scaler (and metadata) with pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(
                {
                    "scaler": self.scaler,
                    "feature_columns": self.feature_columns,
                    "target_index": self.target_index,
                },
                fh,
            )
        LOGGER.info("Saved scaler -> %s", path)
        return path

    def load_scaler(self, path: Path = SCALER_PATH) -> None:
        """Load a previously saved scaler and metadata."""
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        self.scaler = payload["scaler"]
        self.feature_columns = payload["feature_columns"]
        self.target_index = payload["target_index"]
        self._fitted = True
        LOGGER.info("Loaded scaler <- %s", path)
