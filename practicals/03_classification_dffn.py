# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 3: Classification using Deep Feed Forward Network
===========================================================
CO-1 | Build a deep neural network classifier (Breast Cancer dataset).

Activities:
  1. Data preprocessing
  2. Model training and testing
  3. Analyze confusion matrix and accuracy
"""

from __future__ import annotations

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("PRACTICAL 3: Classification using Deep Feed Forward Network")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Load data (Breast Cancer Wisconsin — classic Kaggle-style tabular task)
# ---------------------------------------------------------------------------
print("\n[1] Load Breast Cancer dataset")
data = load_breast_cancer()
X = data.data.astype("float32")
y = data.target.astype("float32")
print(f"  Samples   : {X.shape[0]}")
print(f"  Features  : {X.shape[1]}")
print(f"  Classes   : {list(data.target_names)} (0=malignant, 1=benign)")
print(f"  Class bal : malignant={(y == 0).sum()}, benign={(y == 1).sum()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------
print("\n[2] Preprocessing (StandardScaler)")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 3. Deep classifier
# ---------------------------------------------------------------------------
print("\n[3] Train Deep Feed Forward classifier")
model = keras.Sequential(
    [
        layers.Input(shape=(X_train_s.shape[1],)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ],
    name="cancer_classifier",
)
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.summary()

history = model.fit(
    X_train_s,
    y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=32,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        )
    ],
)

# ---------------------------------------------------------------------------
# 4. Confusion matrix & accuracy
# ---------------------------------------------------------------------------
print("\n[4] Confusion matrix & accuracy")
y_prob = model.predict(X_test_s, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
print(f"  Accuracy : {acc:.4f}")
print("\n  Classification report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))
print("  Confusion matrix:\n", cm)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["accuracy"], label="train")
axes[0].plot(history.history["val_accuracy"], label="val")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=data.target_names,
    yticklabels=data.target_names,
    ax=axes[1],
)
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
axes[1].set_title("Confusion Matrix")
fig.tight_layout()
plot_path = os.path.join(OUT_DIR, "03_classification_cm.png")
fig.savefig(plot_path, dpi=120)
plt.close(fig)
print(f"\n  Saved plot -> {plot_path}")

print("\n" + "=" * 70)
print("Practical 3 completed successfully.")
print("=" * 70)
