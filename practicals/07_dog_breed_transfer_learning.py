# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 7: Dog Breed Classification using Transfer Learning
=============================================================
CO-3 | Classify dog breeds with a pretrained CNN (MobileNetV2), fine-tune, evaluate.

Activities:
  1. Use MobileNetV2 pretrained on ImageNet
  2. Fine-tune on ImageWoof (10 dog breeds)
  3. Evaluate classification accuracy
"""

from __future__ import annotations

import os
import tarfile

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "imagewoof2-160")

print("=" * 70)
print("PRACTICAL 7: Dog Breed Classification (Transfer Learning)")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Download ImageWoof2-160 (10 dog breeds, 160px — fast.ai)
# ---------------------------------------------------------------------------
print("\n[1] Download / prepare ImageWoof dog-breed dataset")
archive = keras.utils.get_file(
    "imagewoof2-160.tgz",
    "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-160.tgz",
    cache_dir=os.path.join(os.path.dirname(__file__), "..", "data"),
    cache_subdir="archives",
)
extract_root = os.path.join(os.path.dirname(__file__), "..", "data")
train_dir = os.path.join(extract_root, "imagewoof2-160", "train")
val_dir = os.path.join(extract_root, "imagewoof2-160", "val")

if not os.path.isdir(train_dir):
    print(f"  Extracting {archive} ...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(extract_root)

# Use a subset of breeds for faster CPU training
IMG_SIZE = 128
BATCH = 32
breed_folders = sorted(
    [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
)[:5]
print(f"  Using {len(breed_folders)} breeds: {breed_folders}")

# Build filtered directory structure via keras image_dataset from selected folders
def make_subset_dirs(src_root: str, dst_root: str, breeds: list[str]) -> None:
    import shutil

    if os.path.isdir(dst_root):
        return
    for b in breeds:
        src = os.path.join(src_root, b)
        dst = os.path.join(dst_root, b)
        os.makedirs(dst, exist_ok=True)
        files = sorted(os.listdir(src))[:80]  # cap images per breed
        for f in files:
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))


subset_train = os.path.join(extract_root, "dogs_subset", "train")
subset_val = os.path.join(extract_root, "dogs_subset", "val")
make_subset_dirs(train_dir, subset_train, breed_folders)
make_subset_dirs(val_dir, subset_val, breed_folders)

train_ds = keras.utils.image_dataset_from_directory(
    subset_train,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    label_mode="int",
    seed=42,
)
val_ds = keras.utils.image_dataset_from_directory(
    subset_val,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    label_mode="int",
    seed=42,
)
class_names = train_ds.class_names
num_classes = len(class_names)
print(f"  Classes ({num_classes}): {class_names}")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(500).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# ---------------------------------------------------------------------------
# 2. MobileNetV2 transfer learning
# ---------------------------------------------------------------------------
print("\n[2] Build MobileNetV2 transfer-learning model")
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ],
    name="augment",
)

base = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base.trainable = False

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_augmentation(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = keras.Model(inputs, outputs, name="dog_breed_mobilenet")

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

print("\n[3] Train feature-extractor head")
history1 = model.fit(train_ds, validation_data=val_ds, epochs=5, verbose=1)

# Fine-tune top layers of base
print("\n[4] Fine-tune top MobileNetV2 layers")
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
history2 = model.fit(train_ds, validation_data=val_ds, epochs=4, verbose=1)

# ---------------------------------------------------------------------------
# 5. Evaluate
# ---------------------------------------------------------------------------
print("\n[5] Evaluation")
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"  Validation accuracy : {val_acc:.4f}")
print(f"  Validation loss     : {val_loss:.4f}")

# Combine histories
acc = history1.history["accuracy"] + history2.history["accuracy"]
val_a = history1.history["val_accuracy"] + history2.history["val_accuracy"]
loss = history1.history["loss"] + history2.history["loss"]
val_l = history1.history["val_loss"] + history2.history["val_loss"]

# Sample predictions
for images, labels in val_ds.take(1):
    probs = model.predict(images[:8], verbose=0)
    preds = probs.argmax(axis=1)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].numpy().astype("uint8"))
        color = "green" if preds[i] == labels[i].numpy() else "red"
        ax.set_title(
            f"T:{class_names[labels[i]][:8]}\nP:{class_names[preds[i]][:8]}",
            fontsize=8,
            color=color,
        )
        ax.axis("off")
    fig.suptitle(f"Dog Breed Predictions (val acc={val_acc:.3f})")
    fig.tight_layout()
    pred_path = os.path.join(OUT_DIR, "07_dog_breed_predictions.png")
    fig.savefig(pred_path, dpi=120)
    plt.close(fig)
    print(f"  Saved -> {pred_path}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(acc, label="train")
axes[0].plot(val_a, label="val")
axes[0].axvline(4.5, color="gray", ls="--", lw=1, label="fine-tune start")
axes[0].set_title("Accuracy")
axes[0].legend()
axes[1].plot(loss, label="train")
axes[1].plot(val_l, label="val")
axes[1].axvline(4.5, color="gray", ls="--", lw=1)
axes[1].set_title("Loss")
axes[1].legend()
fig.tight_layout()
curve_path = os.path.join(OUT_DIR, "07_dog_breed_training.png")
fig.savefig(curve_path, dpi=120)
plt.close(fig)
print(f"  Saved -> {curve_path}")

print("\n" + "=" * 70)
print("Practical 7 completed successfully.")
print("=" * 70)
