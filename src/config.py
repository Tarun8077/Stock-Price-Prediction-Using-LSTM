"""
Centralised configuration for the Stock Price Prediction project.

All tunable parameters live here so the rest of the codebase reads from a
single source of truth. Values can be overridden at runtime (e.g. by the CLI
in ``main.py`` or the Streamlit dashboard in ``app.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List


# --------------------------------------------------------------------------- #
# Project paths
# --------------------------------------------------------------------------- #
# Resolve paths relative to the project root so the code works regardless of
# the directory the interpreter is launched from.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
PLOTS_DIR: Path = OUTPUTS_DIR / "plots"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"

MODEL_PATH: Path = MODELS_DIR / "lstm_model.keras"
SCALER_PATH: Path = MODELS_DIR / "scaler.pkl"


@dataclass
class Config:
    """Runtime configuration for the end-to-end pipeline.

    Attributes:
        ticker: Stock symbol understood by Yahoo Finance (e.g. ``AAPL``).
        start_date: Inclusive start date for historical data (``YYYY-MM-DD``).
        end_date: Inclusive end date for historical data (``YYYY-MM-DD``).
        target_column: Column the model learns to predict.
        feature_columns: Columns retained after preprocessing.
        window_size: Number of past timesteps fed into the LSTM.
        train_split: Fraction of the dataset used for training.
        val_split: Fraction of the dataset used for validation.
        lstm_units: Number of units in each LSTM layer.
        dropout_rate: Dropout probability applied after each LSTM layer.
        dense_units: Units in the penultimate dense layer.
        learning_rate: Adam optimiser learning rate.
        epochs: Maximum training epochs (EarlyStopping may stop earlier).
        batch_size: Mini-batch size for training.
        patience: EarlyStopping patience (epochs without val-loss improvement).
        future_horizons: Horizons (in days) for multi-step future forecasts.
        random_seed: Seed for reproducible runs.
    """

    # Data collection
    ticker: str = "AAPL"
    start_date: str = "2018-01-01"
    end_date: str = "2024-12-31"

    # Columns
    # The model is univariate by default (Close only). Price levels and Volume
    # live on wildly different scales; squashing them through one MinMaxScaler
    # drowns the price signal and hurts the LSTM. EDA still uses the full OHLCV
    # frame — only the *model* input is restricted here. Set this to
    # ["Open", "High", "Low", "Close", "Volume"] to train a multivariate model.
    target_column: str = "Close"
    feature_columns: List[str] = field(default_factory=lambda: ["Close"])

    # Sequence / splitting
    window_size: int = 60
    train_split: float = 0.70
    val_split: float = 0.15  # test_split is the remainder (0.15)

    # Normalization scheme for the model input:
    #   "window" -> window-local returns: each window is divided by its last
    #               close and the target is the next-step ratio. Scale-free, so
    #               the LSTM generalises across price regimes (recommended).
    #   "global" -> a single MinMaxScaler fit on the full series (classic, but
    #               struggles on strongly trending prices).
    normalization: str = "window"

    # Model architecture
    lstm_units: int = 64
    dropout_rate: float = 0.2
    dense_units: int = 32

    # Training
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 32
    patience: int = 10

    # Forecasting
    future_horizons: List[int] = field(default_factory=lambda: [7, 30])

    # Reproducibility
    random_seed: int = 42

    @property
    def test_split(self) -> float:
        """Fraction of the dataset used for testing (the remainder)."""
        return round(1.0 - self.train_split - self.val_split, 6)

    def to_dict(self) -> dict:
        """Return the configuration as a plain dictionary (for logging/JSON)."""
        data = asdict(self)
        data["test_split"] = self.test_split
        return data


def ensure_directories() -> None:
    """Create all output directories if they do not already exist."""
    for directory in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, PREDICTIONS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# A module-level default instance for convenience.
DEFAULT_CONFIG = Config()
