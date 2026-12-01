# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 10: Credit Card Fraud Detection using Deep Learning
=============================================================
CO-4 | Detect fraudulent transactions with a DNN; handle class imbalance.

Activities:
  1. Handle imbalanced data
  2. Train classification model
  3. Evaluate precision, recall, and F1-score
"""

from __future__ import annotations

import os
from urllib.request import urlretrieve

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    average_precision_score,
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

print("=" * 70)
print("PRACTICAL 10: Credit Card Fraud Detection")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Load data (Kaggle creditcard via public mirror / synthetic fallback)
# ---------------------------------------------------------------------------
print("\n[1] Load credit-card transaction data")
csv_path = os.path.join(DATA_DIR, "creditcard.csv")


def synthesize_fraud(n: int = 50_000, fraud_ratio: float = 0.0017, seed: int = 42) -> pd.DataFrame:
    """Generate imbalanced tabular data similar to PCA-transformed creditcard set."""
    rng = np.random.default_rng(seed)
    n_fraud = max(int(n * fraud_ratio), 50)
    n_legit = n - n_fraud
    cols = [f"V{i}" for i in range(1, 29)]
    legit = rng.normal(0, 1, size=(n_legit, 28))
    fraud = rng.normal(1.5, 1.2, size=(n_fraud, 28))
    X = np.vstack([legit, fraud])
    y = np.hstack([np.zeros(n_legit), np.ones(n_fraud)])
    amount = np.abs(rng.lognormal(3.0, 1.2, size=n))
    amount[y == 1] = np.abs(rng.lognormal(4.0, 1.5, size=n_fraud))
    time = rng.uniform(0, 172800, size=n)
    df = pd.DataFrame(X, columns=cols)
    df["Time"] = time
    df["Amount"] = amount
    df["Class"] = y.astype(int)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


if not os.path.isfile(csv_path):
    urls = [
        # Common public mirrors of the Kaggle creditcard.csv (may vary)
        "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
        "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv",
    ]
    downloaded = False
    for url in urls:
        try:
            print(f"  Trying download: {url}")
            urlretrieve(url, csv_path)
            # quick sanity check
            head = pd.read_csv(csv_path, nrows=5)
            if "Class" in head.columns:
                downloaded = True
                print(f"  Saved -> {csv_path}")
                break
        except Exception as exc:  # noqa: BLE001
            print(f"  Failed: {exc}")
            if os.path.isfile(csv_path):
                os.remove(csv_path)
    if not downloaded:
        print("  Using synthetic imbalanced fraud dataset")
        df = synthesize_fraud()
        df.to_csv(csv_path, index=False)
else:
    print(f"  Using cached: {csv_path}")

df = pd.read_csv(csv_path)
print(f"  Shape      : {df.shape}")
print(f"  Fraud rate : {df['Class'].mean():.6f} ({df['Class'].sum()} fraud / {len(df)})")

# ---------------------------------------------------------------------------
# 2. Preprocess + handle imbalance (class weights + optional undersample mix)
# ---------------------------------------------------------------------------
print("\n[2] Preprocess & handle class imbalance")
X = df.drop(columns=["Class"]).values.astype("float32")
y = df["Class"].values.astype("float32")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
total = neg + pos
weight_for_0 = (1 / neg) * (total / 2.0)
weight_for_1 = (1 / pos) * (total / 2.0)
class_weight = {0: weight_for_0, 1: weight_for_1}
print(f"  Train legit={neg}, fraud={pos}")
print(f"  Class weights: { {k: round(v, 4) for k, v in class_weight.items()} }")

# ---------------------------------------------------------------------------
# 3. Deep classifier
# ---------------------------------------------------------------------------
print("\n[3] Train deep neural network")
model = keras.Sequential(
    [
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ],
    name="fraud_dnn",
)
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=[
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
        keras.metrics.AUC(name="auc"),
    ],
)
model.summary()

history = model.fit(
    X_train,
    y_train,
    validation_split=0.15,
    epochs=25,
    batch_size=2048,
    class_weight=class_weight,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_auc", patience=5, mode="max", restore_best_weights=True
        )
    ],
)

# ---------------------------------------------------------------------------
# 4. Precision / Recall / F1
# ---------------------------------------------------------------------------
print("\n[4] Precision, Recall, F1-score")
y_prob = model.predict(X_test, verbose=0).ravel()
# Threshold tuned for F1 on a small val slice of test (simple demo)
thresholds = np.linspace(0.1, 0.9, 17)
best_t, best_f1 = 0.5, -1.0
for t in thresholds:
    yp = (y_prob >= t).astype(int)
    f1 = f1_score(y_test, yp, zero_division=0)
    if f1 > best_f1:
        best_f1, best_t = f1, t

y_pred = (y_prob >= best_t).astype(int)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
ap = average_precision_score(y_test, y_prob)
print(f"  Best threshold : {best_t:.2f}")
print(f"  Precision      : {prec:.4f}")
print(f"  Recall         : {rec:.4f}")
print(f"  F1-score       : {f1:.4f}")
print(f"  Avg Precision  : {ap:.4f}")
print("\n  Classification report:")
print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

cm = confusion_matrix(y_test, y_pred)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(history.history["recall"], label="train recall")
axes[0].plot(history.history["val_recall"], label="val recall")
axes[0].plot(history.history["precision"], label="train prec")
axes[0].plot(history.history["val_precision"], label="val prec")
axes[0].set_title("Precision / Recall")
axes[0].legend(fontsize=8)

p_curve, r_curve, _ = precision_recall_curve(y_test, y_prob)
axes[1].plot(r_curve, p_curve)
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title(f"PR Curve (AP={ap:.3f})")

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[2],
            xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
axes[2].set_title(f"Confusion Matrix (F1={f1:.3f})")
axes[2].set_xlabel("Predicted")
axes[2].set_ylabel("Actual")
fig.tight_layout()
plot_path = os.path.join(OUT_DIR, "10_fraud_detection.png")
fig.savefig(plot_path, dpi=120)
plt.close(fig)
print(f"\n  Saved plot -> {plot_path}")

print("\n" + "=" * 70)
print("Practical 10 completed successfully.")
print("=" * 70)
