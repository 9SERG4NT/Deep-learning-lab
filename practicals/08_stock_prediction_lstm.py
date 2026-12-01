# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 8: Stock Market Prediction using Recurrent Neural Networks
====================================================================
CO-4 | Predict stock trends with LSTM on historical NASDAQ (QQQ) data.

Activities:
  1. Prepare sequential data
  2. Implement LSTM network
  3. Visualize predicted vs actual values
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from urllib.request import urlopen, Request

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

print("=" * 70)
print("PRACTICAL 8: Stock Market Prediction using LSTM (NASDAQ / QQQ)")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Load NASDAQ-tracking ETF (QQQ) historical prices
# ---------------------------------------------------------------------------
print("\n[1] Load historical QQQ (NASDAQ-100) price data")
csv_path = os.path.join(DATA_DIR, "qqq_daily.csv")


def download_qqq() -> pd.DataFrame:
    """Download QQQ daily history from Yahoo Finance chart API."""
    period2 = int(datetime.utcnow().timestamp())
    period1 = int((datetime.utcnow() - timedelta(days=365 * 5)).timestamp())
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/QQQ"
        f"?period1={period1}&period2={period2}&interval=1d"
    )
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    result = payload["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(result["timestamp"], unit="s").normalize(),
            "Open": quote["open"],
            "High": quote["high"],
            "Low": quote["low"],
            "Close": quote["close"],
            "Adj Close": result["indicators"]["adjclose"][0]["adjclose"],
            "Volume": quote["volume"],
        }
    )
    df = df.dropna().sort_values("Date").reset_index(drop=True)
    return df


def synthesize_nasdaq_like(n: int = 1260, seed: int = 42) -> pd.DataFrame:
    """Fallback geometric Brownian motion series if download fails."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=datetime.today(), periods=n)
    mu, sigma, s0 = 0.0004, 0.012, 300.0
    rets = rng.normal(mu, sigma, size=n)
    close = s0 * np.exp(np.cumsum(rets))
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": close * (1 + rng.normal(0, 0.002, n)),
            "High": close * (1 + np.abs(rng.normal(0, 0.005, n))),
            "Low": close * (1 - np.abs(rng.normal(0, 0.005, n))),
            "Close": close,
            "Adj Close": close,
            "Volume": rng.integers(20_000_000, 80_000_000, n),
        }
    )


if os.path.isfile(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    print(f"  Loaded cached CSV: {csv_path}")
else:
    try:
        df = download_qqq()
        df.to_csv(csv_path, index=False)
        print(f"  Downloaded QQQ rows={len(df)}")
    except Exception as exc:  # noqa: BLE001
        print(f"  Download failed ({exc}); using synthetic NASDAQ-like series")
        df = synthesize_nasdaq_like()
        df.to_csv(csv_path, index=False)

print(f"  Date range : {df['Date'].min().date()} -> {df['Date'].max().date()}")
print(f"  Rows       : {len(df)}")

close = df["Close"].values.astype("float32").reshape(-1, 1)

# ---------------------------------------------------------------------------
# 2. Prepare sequential windows
# ---------------------------------------------------------------------------
print("\n[2] Prepare sequential data (lookback=60)")
LOOKBACK = 60
scaler = MinMaxScaler()
scaled = scaler.fit_transform(close)


def make_sequences(data: np.ndarray, lookback: int):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback : i, 0])
        y.append(data[i, 0])
    return np.array(X)[..., np.newaxis], np.array(y)


X, y = make_sequences(scaled, LOOKBACK)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
print(f"  Train sequences : {X_train.shape}")
print(f"  Test sequences  : {X_test.shape}")

# ---------------------------------------------------------------------------
# 3. LSTM model
# ---------------------------------------------------------------------------
print("\n[3] Build & train LSTM")
model = keras.Sequential(
    [
        layers.Input(shape=(LOOKBACK, 1)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ],
    name="stock_lstm",
)
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
model.summary()

history = model.fit(
    X_train,
    y_train,
    validation_split=0.1,
    epochs=20,
    batch_size=32,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
    ],
)

# ---------------------------------------------------------------------------
# 4. Predict & metrics
# ---------------------------------------------------------------------------
print("\n[4] Evaluate predicted vs actual")
y_pred_s = model.predict(X_test, verbose=0)
y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
y_pred_inv = scaler.inverse_transform(y_pred_s).ravel()

mae = mean_absolute_error(y_test_inv, y_pred_inv)
rmse = float(np.sqrt(mean_squared_error(y_test_inv, y_pred_inv)))
print(f"  Test MAE  : {mae:.4f}")
print(f"  Test RMSE : {rmse:.4f}")

fig, axes = plt.subplots(2, 1, figsize=(12, 8))
axes[0].plot(history.history["loss"], label="train")
axes[0].plot(history.history["val_loss"], label="val")
axes[0].set_title("LSTM Training Loss")
axes[0].legend()

axes[1].plot(y_test_inv, label="Actual", lw=1.5)
axes[1].plot(y_pred_inv, label="Predicted", lw=1.5)
axes[1].set_title("QQQ / NASDAQ — Predicted vs Actual (test)")
axes[1].set_xlabel("Time step")
axes[1].set_ylabel("Close price")
axes[1].legend()
fig.tight_layout()
plot_path = os.path.join(OUT_DIR, "08_stock_lstm.png")
fig.savefig(plot_path, dpi=120)
plt.close(fig)
print(f"  Saved plot -> {plot_path}")

print("\n" + "=" * 70)
print("Practical 8 completed successfully.")
print("=" * 70)
