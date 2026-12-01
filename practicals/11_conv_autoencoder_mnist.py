# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 11: Convolutional Autoencoder on MNIST Dataset
========================================================
CO-5 | Learn compressed representations and reconstruct handwritten digits.

Activities:
  1. Build encoder-decoder architecture
  2. Train autoencoder
  3. Compare original and reconstructed images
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
print("PRACTICAL 11: Convolutional Autoencoder on MNIST")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Load MNIST
# ---------------------------------------------------------------------------
print("\n[1] Load & preprocess MNIST")
(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()
x_train = np.expand_dims(x_train.astype("float32") / 255.0, -1)
x_test = np.expand_dims(x_test.astype("float32") / 255.0, -1)
print(f"  Train: {x_train.shape}  Test: {x_test.shape}")

# ---------------------------------------------------------------------------
# 2. Encoder-decoder
# ---------------------------------------------------------------------------
print("\n[2] Build convolutional autoencoder")
LATENT_DIM = 32

encoder_inputs = keras.Input(shape=(28, 28, 1), name="encoder_input")
x = layers.Conv2D(32, 3, activation="relu", padding="same", strides=2)(encoder_inputs)
x = layers.Conv2D(64, 3, activation="relu", padding="same", strides=2)(x)
x = layers.Flatten()(x)
latent = layers.Dense(LATENT_DIM, name="latent")(x)
encoder = keras.Model(encoder_inputs, latent, name="encoder")

decoder_inputs = keras.Input(shape=(LATENT_DIM,), name="decoder_input")
x = layers.Dense(7 * 7 * 64, activation="relu")(decoder_inputs)
x = layers.Reshape((7, 7, 64))(x)
x = layers.Conv2DTranspose(64, 3, activation="relu", padding="same", strides=2)(x)
x = layers.Conv2DTranspose(32, 3, activation="relu", padding="same", strides=2)(x)
decoded = layers.Conv2D(1, 3, activation="sigmoid", padding="same")(x)
decoder = keras.Model(decoder_inputs, decoded, name="decoder")

auto_inputs = keras.Input(shape=(28, 28, 1))
auto_outputs = decoder(encoder(auto_inputs))
autoencoder = keras.Model(auto_inputs, auto_outputs, name="conv_autoencoder")
autoencoder.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
encoder.summary()
decoder.summary()

# ---------------------------------------------------------------------------
# 3. Train
# ---------------------------------------------------------------------------
print("\n[3] Train autoencoder")
history = autoencoder.fit(
    x_train,
    x_train,
    validation_split=0.1,
    epochs=10,
    batch_size=256,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
    ],
)

# ---------------------------------------------------------------------------
# 4. Reconstruct & compare
# ---------------------------------------------------------------------------
print("\n[4] Compare original vs reconstructed")
recon = autoencoder.predict(x_test[:16], verbose=0)
mse = float(np.mean((x_test[:1000] - autoencoder.predict(x_test[:1000], verbose=0)) ** 2))
print(f"  Test MSE (1000 samples): {mse:.6f}")

fig, axes = plt.subplots(3, 8, figsize=(14, 5.5))
for i in range(8):
    axes[0, i].imshow(x_test[i].squeeze(), cmap="gray")
    axes[0, i].set_title("Original", fontsize=8)
    axes[0, i].axis("off")
    axes[1, i].imshow(recon[i].squeeze(), cmap="gray")
    axes[1, i].set_title("Recon", fontsize=8)
    axes[1, i].axis("off")
    axes[2, i].imshow(np.abs(x_test[i] - recon[i]).squeeze(), cmap="magma")
    axes[2, i].set_title("|diff|", fontsize=8)
    axes[2, i].axis("off")
fig.suptitle(f"Convolutional Autoencoder — MSE={mse:.5f}")
fig.tight_layout()
recon_path = os.path.join(OUT_DIR, "11_autoencoder_recon.png")
fig.savefig(recon_path, dpi=120)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(history.history["loss"], label="train")
ax.plot(history.history["val_loss"], label="val")
ax.set_title("Autoencoder Loss (MSE)")
ax.set_xlabel("Epoch")
ax.legend()
fig.tight_layout()
curve_path = os.path.join(OUT_DIR, "11_autoencoder_training.png")
fig.savefig(curve_path, dpi=120)
plt.close(fig)
print(f"  Saved -> {recon_path}")
print(f"  Saved -> {curve_path}")

print("\n" + "=" * 70)
print("Practical 11 completed successfully.")
print("=" * 70)
