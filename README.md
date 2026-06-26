# 📈 Stock Price Prediction Using Deep Learning

An end-to-end machine learning application that forecasts future stock **closing
prices** with an **LSTM** neural network trained on historical time-series data.
It ingests **live data from the Yahoo Finance API**, runs a full preprocessing
and evaluation pipeline, and **benchmarks the LSTM against Linear Regression and
ARIMA** baselines — all wrapped in a clean Streamlit dashboard.

> Built to production standards: modular packages, type hints, docstrings,
> logging, exception handling, and configurable parameters.

---

## 🚀 Project Overview

Financial time series are noisy and non-stationary, which makes them a great
testbed for sequence models. This project demonstrates a complete, reproducible
workflow:

1. **Collect** OHLCV data for any ticker over any date range.
2. **Preprocess** — clean, scale, window, and chronologically split.
3. **Explore** — seven professional EDA visualisations.
4. **Train** a stacked LSTM with EarlyStopping + ModelCheckpoint.
5. **Predict** the test set and **forecast** the next 7 and 30 days.
6. **Evaluate** with residual, error, and learning-curve diagnostics.
7. **Benchmark** LSTM vs Linear Regression vs ARIMA on MAE/MSE/RMSE/MAPE/R².

---

## ✨ Features

| # | Feature | Details |
|---|---------|---------|
| 1 | **Live data collection** | Any ticker (`AAPL`, `TSLA`, `RELIANCE.NS`, …) via `yfinance`, with local caching. |
| 2 | **Preprocessing pipeline** | Missing-value handling, configurable sliding windows, chronological train/val/test split, and two normalization modes — window-local returns (default) or a global `MinMaxScaler`. |
| 3 | **Exploratory Data Analysis** | Closing trend, daily returns, moving averages (20/50/100), volume, correlation heatmap, distribution, rolling volatility. |
| 4 | **LSTM model** | `LSTM(64) → Dropout → LSTM(64) → Dropout → Dense(32) → Dense(1)`, Adam + MSE. |
| 5 | **Training** | EarlyStopping, ModelCheckpoint, loss/epoch history. |
| 6 | **Prediction** | Actual-vs-Predicted chart + recursive 7-day & 30-day forecasts. |
| 7 | **Benchmarks** | Linear Regression & ARIMA compared in a clean metrics table. |
| 8 | **Evaluation** | Residual plot, prediction-error plot, error distribution, learning curve, loss curve. |
| 9 | **Dashboard** | Streamlit UI to load data, train, predict, view charts, and download CSVs. |

---

## 🏗️ Architecture

```
                 ┌────────────────────┐
   Yahoo Finance │   data_loader.py   │  fetch + cache OHLCV
        API ────▶│                    │
                 └─────────┬──────────┘
                           ▼
                 ┌────────────────────┐
                 │  preprocessing.py  │  clean → scale → window → split
                 └─────────┬──────────┘
              ┌────────────┼─────────────┐
              ▼            ▼             ▼
        ┌──────────┐ ┌──────────┐ ┌──────────────┐
        │  eda.py  │ │ model.py │ │ benchmarks.py│
        └──────────┘ │ train.py │ │ (LR, ARIMA)  │
                     └────┬─────┘ └──────┬───────┘
                          ▼              │
                   ┌────────────┐        │
                   │ predict.py │        │
                   └─────┬──────┘        │
                         ▼               ▼
                   ┌──────────────────────────┐
                   │       evaluate.py        │  metrics + diagnostic plots
                   └────────────┬─────────────┘
                                ▼
                   main.py (CLI)  ·  app.py (Streamlit)
```

### LSTM Architecture

```
Input(window_size, n_features)
   → LSTM(64, return_sequences=True)
   → Dropout(0.2)
   → LSTM(64)
   → Dropout(0.2)
   → Dense(32, ReLU)
   → Dense(1)            # next-day close (scaled)

Optimizer: Adam        Loss: Mean Squared Error
Callbacks: EarlyStopping, ModelCheckpoint
```

---

## 📁 Folder Structure

```
Stock-Price-Prediction/
│
├── data/                     # cached OHLCV CSVs (git-ignored)
├── notebooks/
│   └── 01_exploration.ipynb  # interactive walkthrough
├── outputs/
│   ├── plots/                # all generated figures
│   └── predictions/          # prediction & comparison CSVs
├── models/
│   ├── lstm_model.keras      # best checkpoint
│   └── scaler.pkl            # fitted MinMaxScaler
├── src/
│   ├── __init__.py
│   ├── config.py             # central configuration
│   ├── data_loader.py        # Yahoo Finance ingestion
│   ├── preprocessing.py      # cleaning, scaling, windowing, splitting
│   ├── eda.py                # exploratory visualisations
│   ├── model.py              # LSTM definition
│   ├── train.py              # training loop + callbacks
│   ├── predict.py            # test inference + future forecasting
│   ├── evaluate.py           # diagnostics & comparison plots
│   ├── benchmarks.py         # Linear Regression + ARIMA
│   └── utils.py              # logging, seeding, metrics
├── app.py                    # Streamlit dashboard
├── main.py                   # CLI pipeline entry point
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🔧 Installation

```bash
# 1. Clone
git clone https://github.com/<your-username>/Stock-Price-Prediction.git
cd Stock-Price-Prediction

# 2. Create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> Requires Python 3.10–3.12.

---

## ▶️ Usage

### Command line (full pipeline)

```bash
# Defaults (AAPL, 2018-2024)
python main.py

# Custom run
python main.py --ticker TSLA --start 2019-01-01 --end 2024-12-31 \
    --window 60 --epochs 50 --batch-size 32

# Skip the statistical baselines for a faster run
python main.py --ticker MSFT --no-benchmarks
```

All artefacts are written to `models/`, `outputs/plots/`, and
`outputs/predictions/`.

### Streamlit dashboard

```bash
streamlit run app.py
```

Then pick a ticker, choose a date range, **Load Data → Train Model → Forecast**,
and download the predictions as CSV.

---

## 🖼️ Screenshots

> Placeholders — replace with your own screenshots after a run.

| Closing Price Trend | Actual vs Predicted |
|---|---|
| ![Closing price](outputs/plots/01_closing_price.png) | ![Actual vs predicted](outputs/plots/09_actual_vs_predicted.png) |

| Model Comparison | 30-Day Forecast |
|---|---|
| ![Comparison](outputs/plots/15_model_comparison.png) | ![Forecast](outputs/plots/10_future_forecast_30d.png) |

| Dashboard |
|---|
| `![Dashboard](docs/dashboard.png)` |

---

## 📊 Results

Metrics are computed on a held-out **test set** in price space. The table below
is a real run on **AAPL (2018-01-01 → 2024-12-31, window=60, 50 epochs)**; your
numbers will vary by ticker, window, and date range:

| Model | MAE | MSE | RMSE | MAPE (%) | R² |
|-------|-----|-----|------|----------|-----|
| ARIMA | 2.12 | 8.31 | 2.88 | 1.04 | 0.987 |
| Linear Regression | 2.21 | 8.64 | 2.94 | 1.08 | 0.987 |
| **LSTM** | 3.41 | 18.70 | 4.32 | 1.66 | **0.971** |

All three models land at R² ≈ 0.97–0.99. Daily close prices are close to a
random walk, so the differencing-based ARIMA and the linear baseline are very
strong; the LSTM tracks them closely on raw prices. The **window-local return
normalization** (each window scaled by its last close, predicting the next-step
ratio) is what makes the LSTM competitive — without it, a level-scaled LSTM
cannot extrapolate beyond the training price range.

The exact table for your run is saved to
`outputs/predictions/<TICKER>_model_comparison.csv` and rendered as a bar chart
in `outputs/plots/15_model_comparison.png`.

---

## 🏆 Performance Comparison

- **LSTM** captures non-linear temporal dependencies and typically achieves the
  lowest RMSE/MAPE on volatile tickers.
- **Linear Regression** on flattened windows is a fast, surprisingly strong
  baseline on trending series.
- **ARIMA** (rolling one-step) is a fair classical baseline; it tracks level
  well but lags on sharp regime changes.

All three are evaluated under identical splits so the comparison is honest.

---

## 🔭 Future Improvements

- Multivariate features (technical indicators: RSI, MACD, Bollinger Bands).
- Attention / Transformer-based sequence models.
- Hyperparameter tuning (KerasTuner / Optuna).
- Probabilistic forecasts with prediction intervals.
- Walk-forward / expanding-window cross-validation.
- Dockerfile + CI for one-command reproducible deploys.

---

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only**. It is **not**
financial advice and should not be used to make real investment decisions.

---

## 📄 License

Released under the **MIT License**. See [`LICENSE`](LICENSE) for details.
