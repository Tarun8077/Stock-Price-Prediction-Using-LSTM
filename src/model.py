"""
LSTM model definition.

Architecture (matches the project specification):

    Input(window, n_features)
        -> LSTM(64, return_sequences=True)
        -> Dropout
        -> LSTM(64)
        -> Dropout
        -> Dense(32, relu)
        -> Dense(1)

Compiled with the Adam optimiser and Mean Squared Error loss.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from .config import Config
from .utils import get_logger

LOGGER = get_logger(__name__)


def build_lstm_model(input_shape: Tuple[int, int], config: Config):
    """Construct and compile the stacked LSTM model.

    Args:
        input_shape: ``(window_size, n_features)`` of a single sample.
        config: Project configuration controlling units, dropout, and the
            learning rate.

    Returns:
        A compiled ``tensorflow.keras.Model`` ready for training.
    """
    # Import Keras lazily so that lightweight utilities (metrics, plotting)
    # don't pay the TensorFlow import cost.
    from tensorflow.keras import Input, Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam

    model = Sequential(name="lstm_stock_predictor")
    model.add(Input(shape=input_shape))
    model.add(LSTM(config.lstm_units, return_sequences=True))
    model.add(Dropout(config.dropout_rate))
    model.add(LSTM(config.lstm_units, return_sequences=False))
    model.add(Dropout(config.dropout_rate))
    model.add(Dense(config.dense_units, activation="relu"))
    model.add(Dense(1))

    model.compile(
        optimizer=Adam(learning_rate=config.learning_rate),
        loss="mean_squared_error",
        metrics=["mae"],
    )
    LOGGER.info("Built LSTM model with input shape %s.", input_shape)
    return model


def load_trained_model(path: str | Path):
    """Load a previously trained Keras model from disk.

    Args:
        path: Path to a ``.keras`` model file.

    Returns:
        The loaded ``tensorflow.keras.Model``.
    """
    from tensorflow.keras.models import load_model

    LOGGER.info("Loading model <- %s", path)
    return load_model(path)
