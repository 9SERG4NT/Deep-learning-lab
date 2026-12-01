# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 5: Hyperparameter Tuning and Model Optimization
=========================================================
CO-2 | Improve deep learning model performance by tuning learning rate,
       batch size, number of layers, and activation functions.

Activities:
  1. Experiment with optimizers
  2. Tune model parameters
  3. Compare validation accuracy
"""

from __future__ import annotations

import os
import itertools

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("PRACTICAL 5: Hyperparameter Tuning and Model Optimization")
print("=" * 70)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
data = load_breast_cancer()
X = data.data.astype("float32")
y = data.target.astype("float32")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)
INPUT_DIM = X_tr.shape[1]


def build_model(
    n_layers: int,
    units: int,
    activation: str,
    optimizer_name: str,
    learning_rate: float,
) -> keras.Model:
    model = keras.Sequential(name="tuned_classifier")
    model.add(layers.Input(shape=(INPUT_DIM,)))
    for _ in range(n_layers):
        model.add(layers.Dense(units, activation=activation))
        units = max(units // 2, 8)
    model.add(layers.Dense(1, activation="sigmoid"))

    if optimizer_name == "adam":
        opt = keras.optimizers.Adam(learning_rate)
    elif optimizer_name == "sgd":
        opt = keras.optimizers.SGD(learning_rate, momentum=0.9)
    elif optimizer_name == "rmsprop":
        opt = keras.optimizers.RMSprop(learning_rate)
    else:
        raise ValueError(optimizer_name)

    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def run_trial(cfg: dict) -> dict:
    tf.keras.utils.set_random_seed(42)
    model = build_model(
        cfg["n_layers"],
        cfg["units"],
        cfg["activation"],
        cfg["optimizer"],
        cfg["lr"],
    )
    history = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=40,
        batch_size=cfg["batch_size"],
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=6, restore_best_weights=True, mode="max"
            )
        ],
    )
    val_acc = max(history.history["val_accuracy"])
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    return {
        **cfg,
        "val_acc": float(val_acc),
        "test_acc": float(test_acc),
        "history": history.history,
    }


# ---------------------------------------------------------------------------
# 1) Optimizer comparison (fixed other HPs)
# ---------------------------------------------------------------------------
print("\n[1] Optimizer comparison")
opt_results = []
for opt_name in ["adam", "sgd", "rmsprop"]:
    cfg = {
        "n_layers": 2,
        "units": 64,
        "activation": "relu",
        "optimizer": opt_name,
        "lr": 1e-3,
        "batch_size": 32,
    }
    r = run_trial(cfg)
    opt_results.append(r)
    print(f"  {opt_name:<8}  val_acc={r['val_acc']:.4f}  test_acc={r['test_acc']:.4f}")

# ---------------------------------------------------------------------------
# 2) Grid search over key hyperparameters
# ---------------------------------------------------------------------------
print("\n[2] Hyperparameter grid search")
grid = {
    "n_layers": [2, 3],
    "units": [32, 64],
    "activation": ["relu", "tanh"],
    "optimizer": ["adam"],
    "lr": [1e-3, 5e-4],
    "batch_size": [16, 32],
}

keys = list(grid.keys())
combos = list(itertools.product(*(grid[k] for k in keys)))
print(f"  Total configurations: {len(combos)}")

grid_results = []
for i, values in enumerate(combos, 1):
    cfg = dict(zip(keys, values))
    r = run_trial(cfg)
    grid_results.append(r)
    print(
        f"  [{i:02d}/{len(combos)}] layers={cfg['n_layers']} units={cfg['units']} "
        f"act={cfg['activation']} lr={cfg['lr']} bs={cfg['batch_size']} "
        f"-> val={r['val_acc']:.4f} test={r['test_acc']:.4f}"
    )

best = max(grid_results, key=lambda r: r["val_acc"])
print("\n[3] Best configuration (by validation accuracy)")
for k in keys:
    print(f"  {k}: {best[k]}")
print(f"  val_acc : {best['val_acc']:.4f}")
print(f"  test_acc: {best['test_acc']:.4f}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Optimizer val curves
for r in opt_results:
    axes[0].plot(r["history"]["val_accuracy"], label=r["optimizer"])
axes[0].set_title("Validation Accuracy by Optimizer")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

# Top-8 configs by val acc
top = sorted(grid_results, key=lambda r: r["val_acc"], reverse=True)[:8]
labels = [
    f"L{r['n_layers']}-{r['units']}-{r['activation']}\nlr{r['lr']}-bs{r['batch_size']}"
    for r in top
]
axes[1].barh(range(len(top)), [r["val_acc"] for r in top], color="#4C72B0")
axes[1].set_yticks(range(len(top)))
axes[1].set_yticklabels(labels, fontsize=8)
axes[1].invert_yaxis()
axes[1].set_xlabel("Val Accuracy")
axes[1].set_title("Top-8 Hyperparameter Configs")
fig.tight_layout()
plot_path = os.path.join(OUT_DIR, "05_hyperparameter_tuning.png")
fig.savefig(plot_path, dpi=120)
plt.close(fig)
print(f"\n  Saved plot -> {plot_path}")

print("\n" + "=" * 70)
print("Practical 5 completed successfully.")
print("=" * 70)
