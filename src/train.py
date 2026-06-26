"""
Model training with EarlyStopping and ModelCheckpoint callbacks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Config, MODEL_PATH, PLOTS_DIR
from .model import build_lstm_model
from .preprocessing import DatasetSplits
from .utils import get_logger, set_global_seed

LOGGER = get_logger(__name__)


def train_model(
    splits: DatasetSplits,
    config: Config,
    model_path: Path = MODEL_PATH,
    verbose: int = 1,
) -> Tuple[object, object]:
    """Train the LSTM model and persist the best checkpoint.

    Args:
        splits: Train/val/test arrays produced by the preprocessor.
        config: Project configuration (epochs, batch size, patience, ...).
        model_path: Where to save the best ``.keras`` model.
        verbose: Keras verbosity level.

    Returns:
        Tuple ``(model, history)`` where ``history`` is the Keras History
        object containing per-epoch loss values.
    """
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

    set_global_seed(config.random_seed)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    input_shape = (splits.X_train.shape[1], splits.X_train.shape[2])
    model = build_lstm_model(input_shape, config)

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=config.patience,
            restore_best_weights=True,
            verbose=verbose,
        ),
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=verbose,
        ),
    ]

    LOGGER.info(
        "Training for up to %d epochs (batch=%d, patience=%d) ...",
        config.epochs,
        config.batch_size,
        config.patience,
    )
    history = model.fit(
        splits.X_train,
        splits.y_train,
        validation_data=(splits.X_val, splits.y_val),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        verbose=verbose,
        shuffle=False,  # preserve temporal order
    )

    LOGGER.info(
        "Training complete. Best val_loss=%.6f after %d epochs.",
        min(history.history["val_loss"]),
        len(history.history["loss"]),
    )
    return model, history


def plot_loss_curve(history, ticker: str = "") -> Path:
    """Plot training vs. validation loss across epochs.

    Args:
        history: Keras History object returned by :func:`train_model`.
        ticker: Optional ticker for the plot title.

    Returns:
        Path to the saved loss-curve figure.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(history.history["loss"], label="Training Loss", linewidth=1.6)
    ax.plot(history.history["val_loss"], label="Validation Loss", linewidth=1.6)
    ax.set_title(f"{ticker} — Training vs Validation Loss".strip(" —"))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE)")
    ax.legend()
    ax.grid(alpha=0.3)
    path = PLOTS_DIR / "08_loss_curve.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    LOGGER.info("Saved loss curve -> %s", path)
    return path
