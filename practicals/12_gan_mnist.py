# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 12: Generative Adversarial Network (GAN)
==================================================
CO-5 | Generate synthetic handwritten digit images with a DCGAN-style model.

Activities:
  1. Implement Generator and Discriminator
  2. Train GAN model
  3. Visualize generated images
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
print("PRACTICAL 12: GAN — Synthetic MNIST Digits")
print("=" * 70)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
print("\n[1] Load MNIST")
(x_train, _), _ = keras.datasets.mnist.load_data()
x_train = (x_train.astype("float32") - 127.5) / 127.5  # [-1, 1]
x_train = np.expand_dims(x_train, -1)
BUFFER = x_train.shape[0]
BATCH = 256
LATENT = 100
EPOCHS = 12

dataset = (
    tf.data.Dataset.from_tensor_slices(x_train)
    .shuffle(BUFFER)
    .batch(BATCH, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)
print(f"  Samples: {BUFFER}, batch={BATCH}, epochs={EPOCHS}")

# ---------------------------------------------------------------------------
# Generator & Discriminator
# ---------------------------------------------------------------------------
print("\n[2] Build Generator and Discriminator")


def build_generator() -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(LATENT,)),
            layers.Dense(7 * 7 * 128, use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(0.2),
            layers.Reshape((7, 7, 128)),
            layers.Conv2DTranspose(64, 5, strides=1, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(0.2),
            layers.Conv2DTranspose(32, 5, strides=2, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(0.2),
            layers.Conv2DTranspose(1, 5, strides=2, padding="same", use_bias=False, activation="tanh"),
        ],
        name="generator",
    )
    return model


def build_discriminator() -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, 5, strides=2, padding="same"),
            layers.LeakyReLU(0.2),
            layers.Dropout(0.3),
            layers.Conv2D(64, 5, strides=2, padding="same"),
            layers.LeakyReLU(0.2),
            layers.Dropout(0.3),
            layers.Flatten(),
            layers.Dense(1),
        ],
        name="discriminator",
    )
    return model


generator = build_generator()
discriminator = build_discriminator()
generator.summary()
discriminator.summary()

bce = keras.losses.BinaryCrossentropy(from_logits=True)
gen_opt = keras.optimizers.Adam(1e-4)
disc_opt = keras.optimizers.Adam(1e-4)


@tf.function
def train_step(images):
    noise = tf.random.normal([BATCH, LATENT])
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        fake = generator(noise, training=True)
        real_out = discriminator(images, training=True)
        fake_out = discriminator(fake, training=True)
        gen_loss = bce(tf.ones_like(fake_out), fake_out)
        disc_loss = bce(tf.ones_like(real_out), real_out) + bce(
            tf.zeros_like(fake_out), fake_out
        )
    gen_grads = gen_tape.gradient(gen_loss, generator.trainable_variables)
    disc_grads = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
    gen_opt.apply_gradients(zip(gen_grads, generator.trainable_variables))
    disc_opt.apply_gradients(zip(disc_grads, discriminator.trainable_variables))
    return gen_loss, disc_loss


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
print("\n[3] Train GAN")
seed = tf.random.normal([16, LATENT])
g_losses, d_losses = [], []

for epoch in range(1, EPOCHS + 1):
    g_epoch, d_epoch, steps = 0.0, 0.0, 0
    for batch in dataset:
        g, d = train_step(batch)
        g_epoch += float(g)
        d_epoch += float(d)
        steps += 1
    g_losses.append(g_epoch / steps)
    d_losses.append(d_epoch / steps)
    print(f"  Epoch {epoch:02d}/{EPOCHS}  gen_loss={g_losses[-1]:.4f}  disc_loss={d_losses[-1]:.4f}")

# ---------------------------------------------------------------------------
# Visualize generated images
# ---------------------------------------------------------------------------
print("\n[4] Visualize generated images")
fake = generator(seed, training=False).numpy()
fake = (fake + 1.0) / 2.0  # [0, 1]

fig, axes = plt.subplots(4, 4, figsize=(7, 7))
for i, ax in enumerate(axes.flat):
    ax.imshow(fake[i].squeeze(), cmap="gray")
    ax.axis("off")
fig.suptitle("GAN Generated MNIST Digits")
fig.tight_layout()
gen_path = os.path.join(OUT_DIR, "12_gan_generated.png")
fig.savefig(gen_path, dpi=120)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(g_losses, label="Generator")
ax.plot(d_losses, label="Discriminator")
ax.set_title("GAN Losses")
ax.set_xlabel("Epoch")
ax.legend()
fig.tight_layout()
loss_path = os.path.join(OUT_DIR, "12_gan_losses.png")
fig.savefig(loss_path, dpi=120)
plt.close(fig)
print(f"  Saved -> {gen_path}")
print(f"  Saved -> {loss_path}")

print("\n" + "=" * 70)
print("Practical 12 completed successfully.")
print("=" * 70)
