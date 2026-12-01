# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 1: Introduction to Deep Learning Frameworks
======================================================
CO-1 | Explore TensorFlow/Keras environment, create a basic neural network,
understand tensors, layers, activation functions, and optimizers.

Activities:
  1. Install / verify TensorFlow & Keras
  2. Explore tensors, layers, activations, optimizers
  3. Create a simple neural network
  4. Compile and train on a toy classification task
"""

from __future__ import annotations

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("=" * 70)
print("PRACTICAL 1: Introduction to Deep Learning Frameworks")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Environment check
# ---------------------------------------------------------------------------
print("\n[1] Environment")
print(f"  TensorFlow version : {tf.__version__}")
print(f"  Keras version      : {keras.__version__}")
print(f"  Eager execution    : {tf.executing_eagerly()}")
gpus = tf.config.list_physical_devices("GPU")
print(f"  GPUs available     : {len(gpus)} -> {gpus if gpus else 'CPU only'}")

# ---------------------------------------------------------------------------
# 2. Tensors
# ---------------------------------------------------------------------------
print("\n[2] Tensors")
scalar = tf.constant(3.14)
vector = tf.constant([1.0, 2.0, 3.0])
matrix = tf.constant([[1.0, 2.0], [3.0, 4.0]])
print(f"  Scalar : {scalar.numpy()} | shape={scalar.shape} dtype={scalar.dtype}")
print(f"  Vector : {vector.numpy()} | shape={vector.shape}")
print(f"  Matrix :\n{matrix.numpy()} | shape={matrix.shape}")
print(f"  Matrix @ Matrix.T =\n{(matrix @ tf.transpose(matrix)).numpy()}")

# ---------------------------------------------------------------------------
# 3. Layers, activations, optimizers overview
# ---------------------------------------------------------------------------
print("\n[3] Common building blocks")
print("  Dense layers     : fully connected units")
print("  Activations      : relu, sigmoid, softmax, tanh")
print("  Optimizers       : SGD, Adam, RMSprop")
print("  Losses           : SparseCategoricalCrossentropy, MSE, BinaryCrossentropy")

x_demo = tf.constant([[-1.0, 0.0, 2.0]])
for name in ("relu", "sigmoid", "tanh", "softmax"):
    y = keras.activations.get(name)(x_demo)
    print(f"  {name:8s}({x_demo.numpy().tolist()}) -> {np.round(y.numpy(), 4)}")

# ---------------------------------------------------------------------------
# 4. Toy dataset (XOR-like binary classification via make_circles-style)
# ---------------------------------------------------------------------------
print("\n[4] Create toy dataset & simple neural network")
rng = np.random.default_rng(42)
n = 1000
# Two interlocking moons approximated with Gaussians for simplicity
X0 = rng.normal(loc=[-1.0, -1.0], scale=0.4, size=(n // 2, 2))
X1 = rng.normal(loc=[1.0, 1.0], scale=0.4, size=(n // 2, 2))
X = np.vstack([X0, X1]).astype("float32")
y = np.hstack([np.zeros(n // 2), np.ones(n // 2)]).astype("float32")

idx = rng.permutation(n)
X, y = X[idx], y[idx]
split = int(0.8 * n)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = keras.Sequential(
    [
        layers.Input(shape=(2,)),
        layers.Dense(16, activation="relu", name="hidden_1"),
        layers.Dense(8, activation="relu", name="hidden_2"),
        layers.Dense(1, activation="sigmoid", name="output"),
    ],
    name="simple_nn",
)
model.summary()

# ---------------------------------------------------------------------------
# 5. Compile & train
# ---------------------------------------------------------------------------
print("\n[5] Compile and train")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1,
)

# ---------------------------------------------------------------------------
# 6. Evaluate
# ---------------------------------------------------------------------------
print("\n[6] Evaluation")
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"  Test loss     : {loss:.4f}")
print(f"  Test accuracy : {acc:.4f}")

preds = (model.predict(X_test[:5], verbose=0).ravel() > 0.5).astype(int)
print(f"  Sample preds  : {preds.tolist()}")
print(f"  Sample labels : {y_test[:5].astype(int).tolist()}")

final_train_acc = history.history["accuracy"][-1]
final_val_acc = history.history["val_accuracy"][-1]
print(f"\n  Final train accuracy : {final_train_acc:.4f}")
print(f"  Final val accuracy   : {final_val_acc:.4f}")

print("\n" + "=" * 70)
print("Practical 1 completed successfully.")
print("=" * 70)
