# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 6: Handwritten Digit Recognition using CNN
====================================================
CO-3 | Design a CNN to recognize handwritten digits on MNIST.

Activities:
  1. Build CNN architecture
  2. Train and evaluate model
  3. Display prediction results
"""

from __future__ import annotations

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("PRACTICAL 6: Handwritten Digit Recognition using CNN (MNIST)")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Load & preprocess MNIST
# ---------------------------------------------------------------------------
print("\n[1] Load MNIST dataset")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
print(f"  Train : {x_train.shape}, labels={y_train.shape}")
print(f"  Test  : {x_test.shape}, labels={y_test.shape}")

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

# ---------------------------------------------------------------------------
# 2. CNN architecture
# ---------------------------------------------------------------------------
print("\n[2] Build CNN architecture")
model = keras.Sequential(
    [
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(10, activation="softmax"),
    ],
    name="mnist_cnn",
)
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ---------------------------------------------------------------------------
# 3. Train & evaluate
# ---------------------------------------------------------------------------
print("\n[3] Train CNN")
history = model.fit(
    x_train,
    y_train,
    validation_split=0.1,
    epochs=8,
    batch_size=128,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=2, restore_best_weights=True, mode="max"
        )
    ],
)

print("\n[4] Evaluate")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"  Test loss     : {test_loss:.4f}")
print(f"  Test accuracy : {test_acc:.4f}")

# ---------------------------------------------------------------------------
# 5. Display prediction results
# ---------------------------------------------------------------------------
print("\n[5] Sample predictions")
probs = model.predict(x_test[:16], verbose=0)
preds = probs.argmax(axis=1)
for i in range(16):
    print(f"  idx={i:02d}  true={y_test[i]}  pred={preds[i]}  conf={probs[i].max():.3f}")

from sklearn.metrics import confusion_matrix
import seaborn as sns

y_all = model.predict(x_test, verbose=0).argmax(axis=1)
cm = confusion_matrix(y_test, y_all)

fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.2])

ax_acc = fig.add_subplot(gs[0, 0])
ax_acc.plot(history.history["accuracy"], label="train")
ax_acc.plot(history.history["val_accuracy"], label="val")
ax_acc.set_title("Accuracy")
ax_acc.set_xlabel("Epoch")
ax_acc.legend()

ax_loss = fig.add_subplot(gs[0, 1])
ax_loss.plot(history.history["loss"], label="train")
ax_loss.plot(history.history["val_loss"], label="val")
ax_loss.set_title("Loss")
ax_loss.set_xlabel("Epoch")
ax_loss.legend()

# 4x4 prediction grid
digit_gs = gs[1, 0].subgridspec(4, 4, wspace=0.3, hspace=0.5)
for i in range(16):
    ax = fig.add_subplot(digit_gs[i // 4, i % 4])
    ax.imshow(x_test[i].squeeze(), cmap="gray")
    color = "green" if preds[i] == y_test[i] else "red"
    ax.set_title(f"T{y_test[i]}->P{preds[i]}", fontsize=8, color=color)
    ax.axis("off")

ax_cm = fig.add_subplot(gs[1, 1])
sns.heatmap(cm, annot=False, cmap="Blues", ax=ax_cm)
ax_cm.set_title("Confusion Matrix")
ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")

fig.suptitle(f"MNIST CNN — Test Accuracy: {test_acc:.4f}", fontsize=13)
fig.tight_layout()
plot_path = os.path.join(OUT_DIR, "06_mnist_cnn.png")
fig.savefig(plot_path, dpi=120)
plt.close(fig)
print(f"\n  Saved plot -> {plot_path}")

print("\n" + "=" * 70)
print("Practical 6 completed successfully.")
print("=" * 70)
