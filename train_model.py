"""Download MNIST (once), train a CNN, and save the model locally."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.model import build_model

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
DATA_FILE = DATA_DIR / "mnist.npz"
MODEL_FILE = MODEL_DIR / "mnist_cnn.keras"
METRICS_FILE = REPORT_DIR / "training_metrics.json"


def load_dataset():
    """Use a project-local dataset cache; download it only on first run."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if DATA_FILE.exists():
        print("Loading MNIST from the local project cache...")
        with np.load(DATA_FILE) as data:
            return (
                (data["x_train"], data["y_train"]),
                (data["x_test"], data["y_test"]),
            )

    print("Downloading MNIST for the first time. Internet is required now...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    np.savez_compressed(
        DATA_FILE,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    print(f"A local copy was saved to: {DATA_FILE}")
    return (x_train, y_train), (x_test, y_test)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MNIST CNN model.")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs (default: 5)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128)")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("epochs and batch-size must both be positive integers.")

    np.random.seed(42)
    tf.random.set_seed(42)

    (x_train, y_train), (x_test, y_test) = load_dataset()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=2, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_FILE),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    print("\nStarting training...")
    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    print("\nEvaluating on the separate test set...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    # Save the best restored model even if the checkpoint callback did not run.
    model.save(MODEL_FILE)

    metrics = {
        "epochs_requested": args.epochs,
        "epochs_completed": len(history.history.get("loss", [])),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "training_accuracy": [float(v) for v in history.history.get("accuracy", [])],
        "validation_accuracy": [float(v) for v in history.history.get("val_accuracy", [])],
        "training_loss": [float(v) for v in history.history.get("loss", [])],
        "validation_loss": [float(v) for v in history.history.get("val_loss", [])],
    }
    METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nTraining completed.")
    print(f"Test accuracy: {test_accuracy:.2%}")
    print(f"Saved model: {MODEL_FILE}")
    print(f"Saved metrics: {METRICS_FILE}")


if __name__ == "__main__":
    main()
