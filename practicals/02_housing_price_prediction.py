# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 2: Housing Price Prediction using Deep Feed Forward Network
=====================================================================
CO-1 | Predict house prices using a Deep Feed Forward Neural Network.

Activities:
  1. Data preprocessing and normalization
  2. Design DFFN architecture
  3. Evaluate using MAE, MSE, and RMSE
"""

from __future__ import annotations

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("PRACTICAL 2: Housing Price Prediction (Deep Feed Forward Network)")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Load & explore data (California Housing ~ Kaggle-style tabular housing)
# ---------------------------------------------------------------------------
print("\n[1] Load California Housing dataset")
housing = fetch_california_housing(as_frame=True)
df: pd.DataFrame = housing.frame
print(f"  Shape      : {df.shape}")
print(f"  Features   : {list(housing.feature_names)}")
print(f"  Target     : MedHouseVal (in $100,000s)")
print(df.describe().round(3).to_string())

X = df.drop(columns=["MedHouseVal"]).values.astype("float32")
y = df["MedHouseVal"].values.astype("float32")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------------------------------
# 2. Preprocessing / normalization
# ---------------------------------------------------------------------------
print("\n[2] Preprocessing & normalization (StandardScaler)")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
print(f"  Train mean ~0 : {X_train_s.mean(axis=0).round(4)}")
print(f"  Train std  ~1 : {X_train_s.std(axis=0).round(4)}")

# ---------------------------------------------------------------------------
# 3. Deep Feed Forward Network
# ---------------------------------------------------------------------------
print("\n[3] Design Deep Feed Forward Network")
model = keras.Sequential(
    [
        layers.Input(shape=(X_train_s.shape[1],)),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),  # linear output for regression
    ],
    name="housing_dffn",
)
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
model.summary()

history = model.fit(
    X_train_s,
    y_train,
    validation_split=0.2,
    epochs=40,
    batch_size=64,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        )
    ],
)

# ---------------------------------------------------------------------------
# 4. Evaluate MAE, MSE, RMSE
# ---------------------------------------------------------------------------
print("\n[4] Evaluation (MAE, MSE, RMSE)")
y_pred = model.predict(X_test_s, verbose=0).ravel()
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = float(np.sqrt(mse))
print(f"  MAE  : {mae:.4f}")
print(f"  MSE  : {mse:.4f}")
print(f"  RMSE : {rmse:.4f}")

# ---------------------------------------------------------------------------
# 5. Plots
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history["loss"], label="train")
axes[0].plot(history.history["val_loss"], label="val")
axes[0].set_title("Loss (MSE)")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].scatter(y_test[:500], y_pred[:500], alpha=0.4, s=12)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[1].plot(lims, lims, "r--", lw=1)
axes[1].set_xlabel("Actual")
axes[1].set_ylabel("Predicted")
axes[1].set_title("Predicted vs Actual (sample)")
fig.tight_layout()
plot_path = os.path.join(OUT_DIR, "02_housing_prediction.png")
fig.savefig(plot_path, dpi=120)
plt.close(fig)
print(f"\n  Saved plot -> {plot_path}")

print("\n" + "=" * 70)
print("Practical 2 completed successfully.")
print("=" * 70)
