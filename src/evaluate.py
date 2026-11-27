"""Evaluate the trained GTSRB MobileNetV2 model on the official test set."""

import argparse
import json
import os
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from data import build_test_dataset

DEFAULT_IMG_SIZE = 128
DEFAULT_BATCH_SIZE = 64
ROOT_DIR = Path(__file__).resolve().parents[1]


def evaluate(args):
    """Run test evaluation, save confusion matrix, and write metrics JSON."""
    if not os.path.isfile(args.model_path):
        raise FileNotFoundError(
            f"Model not found at '{args.model_path}'. Train or run app.py to download it first."
        )

    model = tf.keras.models.load_model(args.model_path)
    test_ds = build_test_dataset(args.data_dir, args.img_size, args.batch_size)

    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred = model.predict(test_ds, verbose=1).argmax(axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    print(classification_report(y_true, y_pred, digits=3))

    os.makedirs(args.results_dir, exist_ok=True)
    cm_path = os.path.join(args.results_dir, "confusion_matrix.png")
    plt.figure(figsize=(14, 12))
    sns.heatmap(confusion_matrix(y_true, y_pred), cmap="Blues", cbar=False)
    plt.title("Confusion Matrix (GTSRB test set)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Single-image latency benchmark (1 warmup + 50 timed predictions)
    sample = np.random.rand(1, args.img_size, args.img_size, 3).astype("float32") * 255.0
    model.predict(sample, verbose=0)
    t0 = time.time()
    for _ in range(50):
        model.predict(sample, verbose=0)
    latency_ms = (time.time() - t0) / 50.0 * 1000.0

    params = int(model.count_params())
    metrics = {
        "accuracy": round(acc, 4),
        "macro_f1": f1,
        "latency_ms": latency_ms,
        "params": params,
    }
    json_path = os.path.join(args.results_dir, "ours.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f)

    print(
        f"Test acc {acc * 100:.2f}% | Macro F1 {f1:.4f} | "
        f"Latency {latency_ms:.1f} ms | Params {params:,}"
    )
    print(f"Saved {cm_path} and {json_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate GTSRB MobileNetV2 model.")
    parser.add_argument("--data-dir", default=str(ROOT_DIR / "data" / "gtsrb"), help="Path to GTSRB root directory")
    parser.add_argument("--model-path", default=str(ROOT_DIR / "models" / "model.keras"), help="Trained Keras model path")
    parser.add_argument("--results-dir", default=str(ROOT_DIR / "results"), help="Output directory for metrics and plots")
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, help="Square input image size")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
