"""
Streamlit dashboard for the Stock Price Prediction project.

Run with:
    streamlit run app.py

Lets a user pick a ticker and date range, run EDA, train the LSTM, view all
charts, inspect the benchmark comparison, and download predictions as CSV.
"""

from __future__ import annotations

import io
from datetime import date

import pandas as pd
import streamlit as st

from src.benchmarks import build_comparison_table, run_arima, run_linear_regression
from src.config import Config, ensure_directories
from src.data_loader import DataLoadError, fetch_stock_data
from src.eda import generate_all_eda
from src.evaluate import (
    plot_error_distribution,
    plot_learning_curve,
    plot_model_comparison,
    plot_prediction_error,
    plot_residuals,
)
from src.predict import (
    forecast_future,
    plot_actual_vs_predicted,
    predict_test_set,
)
from src.preprocessing import Preprocessor
from src.train import plot_loss_curve, train_model

POPULAR_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "TSLA", "NVDA", "AMZN", "META",
    "TCS.NS", "RELIANCE.NS",
]

st.set_page_config(
    page_title="Stock Price Prediction — LSTM",
    page_icon="📈",
    layout="wide",
)


# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
def sidebar() -> dict:
    """Render the sidebar and return the user's selections."""
    st.sidebar.header("⚙️ Configuration")

    ticker = st.sidebar.selectbox("Stock Ticker", POPULAR_TICKERS, index=0)
    custom = st.sidebar.text_input("…or enter a custom ticker", "")
    ticker = custom.strip().upper() or ticker

    col1, col2 = st.sidebar.columns(2)
    start = col1.date_input("Start date", date(2018, 1, 1))
    end = col2.date_input("End date", date(2024, 12, 31))

    window = st.sidebar.slider("Window size (days)", 20, 120, 60, step=10)
    epochs = st.sidebar.slider("Max epochs", 5, 150, 30, step=5)
    batch_size = st.sidebar.select_slider("Batch size", [16, 32, 64, 128], value=32)
    run_benchmarks = st.sidebar.checkbox("Compare vs Linear Regression & ARIMA", True)

    return {
        "ticker": ticker,
        "start": str(start),
        "end": str(end),
        "window": window,
        "epochs": epochs,
        "batch_size": batch_size,
        "run_benchmarks": run_benchmarks,
    }


# --------------------------------------------------------------------------- #
# Main app
# --------------------------------------------------------------------------- #
def main() -> None:
    """Render the Streamlit application."""
    ensure_directories()

    st.title("📈 Stock Price Prediction Using Deep Learning")
    st.caption(
        "LSTM forecasting with live Yahoo Finance data, benchmarked against "
        "Linear Regression and ARIMA."
    )

    opts = sidebar()
    config = Config(
        ticker=opts["ticker"],
        start_date=opts["start"],
        end_date=opts["end"],
        window_size=opts["window"],
        epochs=opts["epochs"],
        batch_size=opts["batch_size"],
    )

    # ---- Load data ----------------------------------------------------- #
    if st.sidebar.button("📥 Load Data", use_container_width=True):
        try:
            with st.spinner(f"Downloading {config.ticker} ..."):
                df = fetch_stock_data(
                    config.ticker, config.start_date, config.end_date
                )
            st.session_state["df"] = df
            st.session_state["config"] = config
            st.success(f"Loaded {len(df):,} rows for {config.ticker}.")
        except DataLoadError as exc:
            st.error(f"Could not load data: {exc}")

    if "df" not in st.session_state:
        st.info("👈 Configure options and click **Load Data** to begin.")
        return

    df: pd.DataFrame = st.session_state["df"]
    config = st.session_state["config"]

    # ---- Tabs ---------------------------------------------------------- #
    tab_data, tab_eda, tab_train, tab_results = st.tabs(
        ["📊 Data", "🔍 EDA", "🧠 Train & Predict", "🏆 Results"]
    )

    with tab_data:
        st.subheader(f"{config.ticker} — Raw Data")
        st.dataframe(df.tail(15), use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Latest Close", f"{df['Close'].iloc[-1]:.2f}")
        change = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100
        c3.metric("Total Return", f"{change:.1f}%")
        st.line_chart(df["Close"])

    with tab_eda:
        st.subheader("Exploratory Data Analysis")
        if st.button("Generate EDA plots"):
            # EDA uses the full OHLCV frame, independent of the model features.
            eda_df = df.ffill().bfill().dropna()
            with st.spinner("Rendering charts ..."):
                paths = generate_all_eda(eda_df, config.ticker)
            cols = st.columns(2)
            for i, p in enumerate(paths):
                cols[i % 2].image(str(p), use_container_width=True)

    with tab_train:
        st.subheader("Train the LSTM model")
        if st.button("🚀 Train Model", type="primary"):
            preprocessor = Preprocessor(config)
            cleaned = preprocessor.clean(df)
            try:
                splits = preprocessor.build_datasets(df)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()
            preprocessor.save_scaler()

            with st.spinner("Training ... this may take a minute."):
                model, history = train_model(splits, config, verbose=0)
            st.success("Training complete!")

            loss_path = plot_loss_curve(history, config.ticker)
            st.image(str(loss_path), caption="Loss curve", use_container_width=True)

            # Test-set prediction.
            result = predict_test_set(model, splits, preprocessor)
            n_seq = len(splits.X_train) + len(splits.X_val) + len(splits.X_test)
            test_dates = cleaned.index[config.window_size:][
                n_seq - len(splits.X_test):n_seq
            ]
            avp = plot_actual_vs_predicted(
                result["y_true"], result["y_pred"], test_dates, config.ticker
            )
            st.image(str(avp), use_container_width=True)

            # Persist artefacts in session for the Results tab.
            st.session_state["model"] = model
            st.session_state["history"] = history
            st.session_state["splits"] = splits
            st.session_state["preprocessor"] = preprocessor
            st.session_state["cleaned"] = cleaned
            st.session_state["test_result"] = result
            st.session_state["test_dates"] = test_dates

            # Downloadable predictions.
            pred_df = pd.DataFrame(
                {
                    "Date": test_dates,
                    "Actual_Close": result["y_true"],
                    "Predicted_Close": result["y_pred"],
                }
            )
            st.download_button(
                "⬇️ Download test predictions (CSV)",
                pred_df.to_csv(index=False).encode(),
                file_name=f"{config.ticker}_predictions.csv",
                mime="text/csv",
            )

        # Future forecast.
        if "model" in st.session_state:
            st.divider()
            st.subheader("Future Forecast")
            horizon = st.radio("Horizon", [7, 30], horizontal=True)
            if st.button("🔮 Forecast future"):
                fc = forecast_future(
                    st.session_state["model"],
                    st.session_state["cleaned"],
                    st.session_state["preprocessor"],
                    int(horizon),
                )
                st.line_chart(fc["Predicted_Close"])
                st.dataframe(fc, use_container_width=True)
                st.download_button(
                    f"⬇️ Download {horizon}-day forecast (CSV)",
                    fc.to_csv().encode(),
                    file_name=f"{config.ticker}_forecast_{horizon}d.csv",
                    mime="text/csv",
                )

    with tab_results:
        st.subheader("Evaluation & Benchmark Comparison")
        if "model" not in st.session_state:
            st.info("Train a model first (see the **Train & Predict** tab).")
        else:
            result = st.session_state["test_result"]
            splits = st.session_state["splits"]
            preprocessor = st.session_state["preprocessor"]
            cleaned = st.session_state["cleaned"]
            test_dates = st.session_state["test_dates"]
            history = st.session_state["history"]

            # Diagnostic plots.
            res = plot_residuals(result["y_true"], result["y_pred"], config.ticker)
            err = plot_prediction_error(
                result["y_true"], result["y_pred"], test_dates, config.ticker
            )
            dist = plot_error_distribution(
                result["y_true"], result["y_pred"], config.ticker
            )
            lc = plot_learning_curve(history, config.ticker)
            cols = st.columns(2)
            for i, p in enumerate([res, err, dist, lc]):
                cols[i % 2].image(str(p), use_container_width=True)

            # Benchmark comparison.
            metrics_by_model = {"LSTM": result["metrics"]}
            if opts["run_benchmarks"]:
                with st.spinner("Running baselines ..."):
                    try:
                        _, lr_m = run_linear_regression(splits, preprocessor)
                        metrics_by_model["LinearRegression"] = lr_m
                    except Exception as exc:
                        st.warning(f"Linear Regression failed: {exc}")
                    try:
                        _, ar_m = run_arima(
                            cleaned["Close"], n_test=len(splits.X_test)
                        )
                        metrics_by_model["ARIMA"] = ar_m
                    except Exception as exc:
                        st.warning(f"ARIMA failed: {exc}")

            comparison = build_comparison_table(metrics_by_model)
            st.dataframe(comparison, use_container_width=True)
            comp_plot = plot_model_comparison(comparison, config.ticker)
            st.image(str(comp_plot), use_container_width=True)


if __name__ == "__main__":
    main()
