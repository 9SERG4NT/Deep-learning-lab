# Name : Sumukh Chourasia
# PRN  : 23070521155

"""
Practical 9: Slot Filling using Recurrent Neural Networks
=========================================================
CO-4 | Sequence labeling for Spoken Language Understanding (BIO slots) with BiLSTM.

Activities:
  1. Text preprocessing
  2. Train sequence labeling model
  3. Evaluate prediction accuracy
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
print("PRACTICAL 9: Slot Filling using BiLSTM (SLU)")
print("=" * 70)

# ---------------------------------------------------------------------------
# Mini ATIS-style corpus (utterance tokens + BIO slot tags)
# ---------------------------------------------------------------------------
RAW = [
    ("i want to fly from boston to new york tomorrow",
     "O O O O O B-fromloc O B-toloc I-toloc B-depart_date"),
    ("show flights from denver to miami on friday",
     "O O O B-fromloc O B-toloc O B-depart_date"),
    ("book a flight from chicago to seattle next monday",
     "O O O O B-fromloc O B-toloc B-depart_date I-depart_date"),
    ("flights from san francisco to los angeles today",
     "O O B-fromloc I-fromloc O B-toloc I-toloc B-depart_date"),
    ("i need a ticket to dallas from atlanta tomorrow morning",
     "O O O O O B-toloc O B-fromloc B-depart_date I-depart_date"),
    ("cheapest flight from boston to washington on sunday",
     "O O O B-fromloc O B-toloc O B-depart_date"),
    ("show me flights from new york to boston next week",
     "O O O O B-fromloc I-fromloc O B-toloc B-depart_date I-depart_date"),
    ("are there any flights from miami to denver on monday",
     "O O O O O B-fromloc O B-toloc O B-depart_date"),
    ("i would like to fly from philadelphia to dallas tomorrow",
     "O O O O O O B-fromloc O B-toloc B-depart_date"),
    ("find flights from seattle to chicago leaving friday",
     "O O O B-fromloc O B-toloc O B-depart_date"),
    ("book flight from atlanta to boston on tuesday",
     "O O O B-fromloc O B-toloc O B-depart_date"),
    ("flights to new york from chicago tomorrow afternoon",
     "O O B-toloc I-toloc O B-fromloc B-depart_date I-depart_date"),
    ("show nonstop flights from denver to boston today",
     "O O O O B-fromloc O B-toloc B-depart_date"),
    ("i want flights from los angeles to miami next friday",
     "O O O O B-fromloc I-fromloc O B-toloc B-depart_date I-depart_date"),
    ("please book a seat from washington to seattle on sunday",
     "O O O O O B-fromloc O B-toloc O B-depart_date"),
    ("any flights from boston to san francisco tomorrow",
     "O O O B-fromloc O B-toloc I-toloc B-depart_date"),
    ("list flights from dallas to philadelphia next monday",
     "O O O B-fromloc O B-toloc B-depart_date I-depart_date"),
    ("i need to go from miami to new york on saturday",
     "O O O O O B-fromloc O B-toloc I-toloc O B-depart_date"),
    ("show me the cheapest fare from chicago to denver friday",
     "O O O O O O B-fromloc O B-toloc B-depart_date"),
    ("flights from boston to atlanta leaving tomorrow morning",
     "O O B-fromloc O B-toloc O B-depart_date I-depart_date"),
    ("book a ticket from seattle to los angeles on thursday",
     "O O O O B-fromloc O B-toloc I-toloc O B-depart_date"),
    ("is there a flight from denver to washington next week",
     "O O O O O B-fromloc O B-toloc B-depart_date I-depart_date"),
    ("i want to travel from philadelphia to miami tomorrow",
     "O O O O O B-fromloc O B-toloc B-depart_date"),
    ("find me a flight from new york to dallas on monday",
     "O O O O O B-fromloc I-fromloc O B-toloc O B-depart_date"),
]

# Duplicate with light variation for more training signal
extra = []
for sent, tags in RAW:
    extra.append((sent.replace("flights", "flight"), tags.replace("flights", "flight") if False else tags))
RAW = RAW + extra

print("\n[1] Text preprocessing")
sentences = [s.split() for s, _ in RAW]
tag_seqs = [t.split() for _, t in RAW]
assert all(len(s) == len(t) for s, t in zip(sentences, tag_seqs))

words = sorted({w for s in sentences for w in s})
tags = sorted({t for seq in tag_seqs for t in seq})
word2idx = {w: i + 2 for i, w in enumerate(words)}  # 0=pad, 1=unk
word2idx["<PAD>"] = 0
word2idx["<UNK>"] = 1
tag2idx = {t: i + 1 for i, t in enumerate(tags)}  # 0=pad
tag2idx["<PAD>"] = 0
idx2tag = {i: t for t, i in tag2idx.items()}

MAX_LEN = max(len(s) for s in sentences)
X = np.array(
    [[word2idx.get(w, 1) for w in s] + [0] * (MAX_LEN - len(s)) for s in sentences],
    dtype="int32",
)
y = np.array(
    [[tag2idx[t] for t in seq] + [0] * (MAX_LEN - len(seq)) for seq in tag_seqs],
    dtype="int32",
)
y_cat = keras.utils.to_categorical(y, num_classes=len(tag2idx))

print(f"  Sentences     : {len(sentences)}")
print(f"  Vocab size    : {len(word2idx)}")
print(f"  Tag set       : {[t for t in tags]}")
print(f"  Max length    : {MAX_LEN}")

# Train/test split
rng = np.random.default_rng(42)
idx = rng.permutation(len(X))
split = int(0.8 * len(X))
train_idx, test_idx = idx[:split], idx[split:]
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y_cat[train_idx], y_cat[test_idx]
y_test_ids = y[test_idx]

# ---------------------------------------------------------------------------
# 2. BiLSTM sequence labeler
# ---------------------------------------------------------------------------
print("\n[2] Train BiLSTM sequence labeling model")
model = keras.Sequential(
    [
        layers.Input(shape=(MAX_LEN,)),
        layers.Embedding(len(word2idx), 64, mask_zero=True),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.TimeDistributed(layers.Dense(32, activation="relu")),
        layers.TimeDistributed(layers.Dense(len(tag2idx), activation="softmax")),
    ],
    name="slot_filling_bilstm",
)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(
    X_train,
    y_train,
    validation_split=0.15,
    epochs=40,
    batch_size=8,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        )
    ],
)

# ---------------------------------------------------------------------------
# 3. Evaluate token-level accuracy (ignore pad)
# ---------------------------------------------------------------------------
print("\n[3] Evaluate prediction accuracy")
probs = model.predict(X_test, verbose=0)
pred_ids = probs.argmax(axis=-1)

mask = y_test_ids != 0
token_acc = (pred_ids[mask] == y_test_ids[mask]).mean()
print(f"  Token-level accuracy (excl. PAD): {token_acc:.4f}")

# Show a few examples
print("\n  Sample predictions:")
for i in range(min(3, len(X_test))):
    tokens = [w for w, wid in zip(
        ["?"] * MAX_LEN, X_test[i]
    )]
    # recover words
    idx2word = {i: w for w, i in word2idx.items()}
    toks = [idx2word.get(wid, "<UNK>") for wid in X_test[i] if wid != 0]
    gold = [idx2tag[t] for t in y_test_ids[i] if t != 0]
    pred = [idx2tag[t] for t in pred_ids[i][: len(toks)]]
    print(f"  Utterance : {' '.join(toks)}")
    print(f"  Gold tags : {' '.join(gold)}")
    print(f"  Pred tags : {' '.join(pred)}")
    print()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["accuracy"], label="train")
axes[0].plot(history.history["val_accuracy"], label="val")
axes[0].set_title("Accuracy")
axes[0].legend()
axes[1].plot(history.history["loss"], label="train")
axes[1].plot(history.history["val_loss"], label="val")
axes[1].set_title("Loss")
axes[1].legend()
fig.suptitle(f"Slot Filling BiLSTM — token acc={token_acc:.3f}")
fig.tight_layout()
plot_path = os.path.join(OUT_DIR, "09_slot_filling.png")
fig.savefig(plot_path, dpi=120)
plt.close(fig)
print(f"  Saved plot -> {plot_path}")

print("\n" + "=" * 70)
print("Practical 9 completed successfully.")
print("=" * 70)
