# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 4: Regularization Techniques for Deep Learning
========================================================
CO-2 | Implement L1/L2 Regularization and Dropout to reduce overfitting
       in Housing Price Prediction.

Activities:
  1. Train baseline model
  2. Apply L1/L2 regularization
  3. Compare performance with Dropout
"""

from __future__ import annotations

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("PRACTICAL 4: Regularization Techniques for Deep Learning")
print("=" * 70)

# ---------------------------------------------------------------------------
# Data (same housing task as Practical 2)
# ---------------------------------------------------------------------------
housing = fetch_california_housing()
X = housing.data.astype("float32")
y = housing.target.astype("float32")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Intentionally capacity-rich + fewer epochs of patience so overfitting gap shows
EPOCHS = 60
BATCH = 64
INPUT_DIM = X_train.shape[1]


def build_model(kind: str) -> keras.Model:
    """kind in {baseline, l2, l1, dropout, l2_dropout}."""
    if kind == "baseline":
        hidden = [
            layers.Dense(256, activation="relu"),
            layers.Dense(128, activation="relu"),
            layers.Dense(64, activation="relu"),
        ]
    elif kind == "l2":
        reg = regularizers.l2(1e-3)
        hidden = [
            layers.Dense(256, activation="relu", kernel_regularizer=reg),
            layers.Dense(128, activation="relu", kernel_regularizer=reg),
            layers.Dense(64, activation="relu", kernel_regularizer=reg),
        ]
    elif kind == "l1":
        reg = regularizers.l1(1e-4)
        hidden = [
            layers.Dense(256, activation="relu", kernel_regularizer=reg),
            layers.Dense(128, activation="relu", kernel_regularizer=reg),
            layers.Dense(64, activation="relu", kernel_regularizer=reg),
        ]
    elif kind == "dropout":
        hidden = [
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
        ]
    elif kind == "l2_dropout":
        reg = regularizers.l2(1e-3)
        hidden = [
            layers.Dense(256, activation="relu", kernel_regularizer=reg),
            layers.Dropout(0.3),
            layers.Dense(128, activation="relu", kernel_regularizer=reg),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu", kernel_regularizer=reg),
            layers.Dropout(0.2),
        ]
    else:
        raise ValueError(kind)

    model = keras.Sequential(
        [layers.Input(shape=(INPUT_DIM,))] + hidden + [layers.Dense(1)],
        name=f"housing_{kind}",
    )
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def train_and_eval(kind: str) -> dict:
    print(f"\n--- Training: {kind} ---")
    model = build_model(kind)
    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            )
        ],
    )
    y_pred = model.predict(X_test, verbose=0).ravel()
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    train_loss = history.history["loss"][-1]
    val_loss = history.history["val_loss"][-1]
    gap = abs(val_loss - train_loss)
    print(f"  Test MAE={mae:.4f}  MSE={mse:.4f}  RMSE={rmse:.4f}")
    print(f"  Final train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  |gap|={gap:.4f}")
    return {
        "kind": kind,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "history": history.history,
        "gap": gap,
    }


kinds = ["baseline", "l2", "l1", "dropout", "l2_dropout"]
results = [train_and_eval(k) for k in kinds]

# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------
print("\n[Comparison]")
print(f"{'Model':<14} {'MAE':>8} {'MSE':>8} {'RMSE':>8} {'|train-val|':>12}")
print("-" * 54)
for r in results:
    print(
        f"{r['kind']:<14} {r['mae']:8.4f} {r['mse']:8.4f} {r['rmse']:8.4f} {r['gap']:12.4f}"
    )

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for r in results:
    axes[0].plot(r["history"]["val_loss"], label=r["kind"])
axes[0].set_title("Validation Loss by Regularization")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE")
axes[0].legend()

names = [r["kind"] for r in results]
maes = [r["mae"] for r in results]
axes[1].bar(names, maes, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#64B5CD"])
axes[1].set_title("Test MAE Comparison")
axes[1].set_ylabel("MAE")
axes[1].tick_params(axis="x", rotation=20)
fig.tight_layout()
plot_path = os.path.join(OUT_DIR, "04_regularization_comparison.png")
fig.savefig(plot_path, dpi=120)
plt.close(fig)
print(f"\n  Saved plot -> {plot_path}")

best = min(results, key=lambda r: r["mae"])
print(f"\n  Best test MAE: {best['kind']} ({best['mae']:.4f})")

print("\n" + "=" * 70)
print("Practical 4 completed successfully.")
print("=" * 70)
