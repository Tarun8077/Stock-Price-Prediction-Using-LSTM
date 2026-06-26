"""
End-to-end CLI pipeline for Stock Price Prediction.

Runs the full workflow:
    1. Fetch live data (Yahoo Finance).
    2. Preprocess (clean, scale, window, split).
    3. Exploratory Data Analysis plots.
    4. Train the LSTM model.
    5. Predict on the test set + future horizons.
    6. Evaluate (residuals, errors, learning curve).
    7. Benchmark against Linear Regression and ARIMA.

Example:
    python main.py --ticker AAPL --start 2018-01-01 --end 2024-12-31 \
        --epochs 50 --window 60
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict

import pandas as pd

from src.benchmarks import build_comparison_table, run_arima, run_linear_regression
from src.config import Config, MODEL_PATH, ensure_directories
from src.data_loader import DataLoadError, fetch_stock_data
from src.eda import generate_all_eda
from src.evaluate import (
    plot_error_distribution,
    plot_learning_curve,
    plot_model_comparison,
    plot_prediction_error,
    plot_residuals,
    save_comparison_table,
)
from src.predict import (
    forecast_future,
    plot_actual_vs_predicted,
    plot_future_forecast,
    predict_test_set,
    save_predictions_csv,
)
from src.preprocessing import Preprocessor
from src.train import plot_loss_curve, train_model
from src.utils import get_logger, set_global_seed

LOGGER = get_logger("main")


def parse_args(argv=None) -> argparse.Namespace:
    """Parse command-line arguments, falling back to config defaults."""
    defaults = Config()
    parser = argparse.ArgumentParser(
        description="Stock Price Prediction Using Deep Learning (LSTM)."
    )
    parser.add_argument("--ticker", default=defaults.ticker, help="Stock symbol, e.g. AAPL")
    parser.add_argument("--start", default=defaults.start_date, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=defaults.end_date, help="End date YYYY-MM-DD")
    parser.add_argument("--window", type=int, default=defaults.window_size, help="Window size")
    parser.add_argument("--epochs", type=int, default=defaults.epochs, help="Max epochs")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Batch size")
    parser.add_argument(
        "--no-benchmarks", action="store_true", help="Skip Linear Regression & ARIMA."
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Force a fresh download from Yahoo Finance."
    )
    return parser.parse_args(argv)


def run_pipeline(config: Config, run_benchmarks: bool = True, use_cache: bool = True) -> Dict:
    """Execute the full training & evaluation pipeline.

    Args:
        config: Project configuration.
        run_benchmarks: Whether to fit Linear Regression and ARIMA baselines.
        use_cache: Whether to reuse cached CSV downloads.

    Returns:
        A dictionary summarising key results (metrics, paths, forecasts).
    """
    ensure_directories()
    set_global_seed(config.random_seed)

    # 1. Data --------------------------------------------------------------
    LOGGER.info("=" * 70)
    LOGGER.info("STEP 1/7 — Fetching data for %s", config.ticker)
    df = fetch_stock_data(
        config.ticker, config.start_date, config.end_date, use_cache=use_cache
    )

    # 2. Preprocess --------------------------------------------------------
    LOGGER.info("STEP 2/7 — Preprocessing")
    preprocessor = Preprocessor(config)
    cleaned = preprocessor.clean(df)
    splits = preprocessor.build_datasets(df)
    preprocessor.save_scaler()

    # 3. EDA ---------------------------------------------------------------
    # EDA runs on the full OHLCV frame (not the model's feature subset) so the
    # volume and correlation plots remain meaningful even for a univariate model.
    LOGGER.info("STEP 3/7 — Exploratory Data Analysis")
    eda_df = df.ffill().bfill().dropna()
    generate_all_eda(eda_df, config.ticker)

    # 4. Train -------------------------------------------------------------
    LOGGER.info("STEP 4/7 — Training LSTM")
    model, history = train_model(splits, config, model_path=MODEL_PATH)
    plot_loss_curve(history, config.ticker)

    # 5. Predict -----------------------------------------------------------
    LOGGER.info("STEP 5/7 — Prediction")
    test_result = predict_test_set(model, splits, preprocessor)

    # Align test predictions with their dates. The first `window` rows are
    # consumed to form the first sequence, so test dates start after that.
    n_total_sequences = len(splits.X_train) + len(splits.X_val) + len(splits.X_test)
    test_dates = cleaned.index[config.window_size:][
        n_total_sequences - len(splits.X_test):n_total_sequences
    ]

    plot_actual_vs_predicted(
        test_result["y_true"], test_result["y_pred"], test_dates, config.ticker
    )
    save_predictions_csv(
        test_result["y_true"], test_result["y_pred"], test_dates, config.ticker
    )

    forecasts = {}
    for horizon in config.future_horizons:
        forecast_df = forecast_future(model, cleaned, preprocessor, horizon)
        plot_future_forecast(cleaned["Close"], forecast_df, config.ticker, horizon)
        forecast_df.to_csv(
            f"outputs/predictions/{config.ticker}_forecast_{horizon}d.csv"
        )
        forecasts[horizon] = forecast_df

    # 6. Evaluate ----------------------------------------------------------
    LOGGER.info("STEP 6/7 — Evaluation")
    plot_residuals(test_result["y_true"], test_result["y_pred"], config.ticker)
    plot_prediction_error(
        test_result["y_true"], test_result["y_pred"], test_dates, config.ticker
    )
    plot_error_distribution(test_result["y_true"], test_result["y_pred"], config.ticker)
    plot_learning_curve(history, config.ticker)

    # 7. Benchmarks --------------------------------------------------------
    metrics_by_model: Dict[str, Dict[str, float]] = {"LSTM": test_result["metrics"]}
    if run_benchmarks:
        LOGGER.info("STEP 7/7 — Benchmark models")
        try:
            _, lr_metrics = run_linear_regression(splits, preprocessor)
            metrics_by_model["LinearRegression"] = lr_metrics
        except Exception as exc:
            LOGGER.warning("Linear Regression failed: %s", exc)
        try:
            _, arima_metrics = run_arima(cleaned["Close"], n_test=len(splits.X_test))
            metrics_by_model["ARIMA"] = arima_metrics
        except Exception as exc:
            LOGGER.warning("ARIMA failed: %s", exc)

    comparison = build_comparison_table(metrics_by_model)
    save_comparison_table(comparison, config.ticker)
    plot_model_comparison(comparison, config.ticker)

    LOGGER.info("=" * 70)
    LOGGER.info("PIPELINE COMPLETE — model comparison:\n%s", comparison.to_string())
    LOGGER.info("Artifacts: models/ , outputs/plots/ , outputs/predictions/")

    return {
        "comparison": comparison,
        "test_metrics": test_result["metrics"],
        "forecasts": forecasts,
        "model_path": str(MODEL_PATH),
    }


def main(argv=None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    config = Config(
        ticker=args.ticker,
        start_date=args.start,
        end_date=args.end,
        window_size=args.window,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    try:
        run_pipeline(
            config,
            run_benchmarks=not args.no_benchmarks,
            use_cache=not args.no_cache,
        )
    except DataLoadError as exc:
        LOGGER.error("Data error: %s", exc)
        return 2
    except Exception as exc:  # pragma: no cover - top-level safety net
        LOGGER.exception("Pipeline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
