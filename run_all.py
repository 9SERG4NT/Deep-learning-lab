"""Run Deep Learning Lab practicals sequentially and report pass/fail."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "practicals/01_intro_to_dl_frameworks.py",
    "practicals/02_housing_price_prediction.py",
    "practicals/03_classification_dffn.py",
    "practicals/04_regularization_techniques.py",
    "practicals/05_hyperparameter_tuning.py",
    "practicals/06_mnist_cnn.py",
    "practicals/07_dog_breed_transfer_learning.py",
    "practicals/08_stock_prediction_lstm.py",
    "practicals/09_slot_filling_rnn.py",
    "practicals/10_credit_card_fraud_detection.py",
    "practicals/11_conv_autoencoder_mnist.py",
    "practicals/12_gan_mnist.py",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run lab practicals")
    parser.add_argument(
        "--from",
        dest="start",
        type=int,
        default=1,
        help="Start from practical number (1-12)",
    )
    parser.add_argument(
        "--to",
        dest="end",
        type=int,
        default=12,
        help="End at practical number (1-12)",
    )
    args = parser.parse_args()
    start = max(1, args.start)
    end = min(12, args.end)
    selected = SCRIPTS[start - 1 : end]

    results = []
    for rel in selected:
        path = ROOT / rel
        print("\n" + "#" * 72)
        print(f"# Running {rel}")
        print("#" * 72)
        t0 = time.time()
        proc = subprocess.run([sys.executable, str(path)], cwd=str(ROOT))
        elapsed = time.time() - t0
        ok = proc.returncode == 0
        results.append((rel, ok, elapsed))
        status = "PASS" if ok else "FAIL"
        print(f"\n>>> {status} ({elapsed:.1f}s) — {rel}")

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for rel, ok, elapsed in results:
        print(f"  [{'OK' if ok else 'FAIL'}] {rel:50s} {elapsed:7.1f}s")
    failed = sum(1 for _, ok, _ in results if not ok)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
