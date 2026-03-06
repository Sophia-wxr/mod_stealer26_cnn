#!/usr/bin/env python3

import os
import sys
import json
from pathlib import Path
from datetime import datetime
import argparse

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Ensure project root (containing `models`) is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow.keras import optimizers, losses  # noqa: E402
from tensorflow.keras.datasets import mnist, cifar10  # noqa: E402

tf.keras.backend.set_floatx("float64")

from models.cnn_models import (  # noqa: E402
    build_mnist_cnn_small,
    build_mnist_cnn_medium,
    build_cifar10_cnn_small,
    build_cifar10_cnn_medium,
)


def load_dataset(name: str):
    if name == "mnist":
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        x_train = x_train.astype("float64") / 255.0
        x_test = x_test.astype("float64") / 255.0
        x_train = np.expand_dims(x_train, -1)
        x_test = np.expand_dims(x_test, -1)
        input_shape = (28, 28, 1)
        num_classes = 10
    elif name == "cifar10":
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        x_train = x_train.astype("float64") / 255.0
        x_test = x_test.astype("float64") / 255.0
        input_shape = (32, 32, 3)
        num_classes = 10
    else:
        raise ValueError(f"Unsupported dataset: {name}")
    return (x_train, y_train), (x_test, y_test), input_shape, num_classes


def build_model(model_name: str, input_shape, num_classes: int) -> tf.keras.Model:
    if model_name == "mnist_cnn_small":
        return build_mnist_cnn_small(input_shape=input_shape, num_classes=num_classes, use_softmax=False)
    if model_name == "mnist_cnn_medium":
        return build_mnist_cnn_medium(input_shape=input_shape, num_classes=num_classes, use_softmax=False)
    if model_name == "cifar10_cnn_small":
        return build_cifar10_cnn_small(input_shape=input_shape, num_classes=num_classes, use_softmax=False)
    if model_name == "cifar10_cnn_medium":
        return build_cifar10_cnn_medium(input_shape=input_shape, num_classes=num_classes, use_softmax=False)
    raise ValueError(f"Unsupported model name: {model_name}")


def default_output_path(model_name: str) -> Path:
    return ROOT / "models" / "cnn" / f"{model_name}.h5"


def main():
    parser = argparse.ArgumentParser(description="Train CNN and log training details.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["mnist_cnn_small", "mnist_cnn_medium", "cifar10_cnn_small", "cifar10_cnn_medium"],
        help="Which CNN model to train.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Mini-batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for Adam optimizer.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output path for trained model (.h5). Default: models/cnn/<model>.h5",
    )

    args = parser.parse_args()

    if args.model.startswith("mnist"):
        dataset_name = "mnist"
    else:
        dataset_name = "cifar10"

    (x_train, y_train), (x_test, y_test), input_shape, num_classes = load_dataset(dataset_name)

    model = build_model(args.model, input_shape=input_shape, num_classes=num_classes)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=args.lr),
        loss=losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    print(f"[+] Training {args.model} on {dataset_name}...")
    history = model.fit(
        x_train,
        y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_data=(x_test, y_test),
        verbose=2,
    )

    print("[+] Evaluating on test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    out_path = Path(args.out) if args.out is not None else default_output_path(args.model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    print(f"[+] Saved trained model to {out_path}")

    # Summarize key training information
    params = model.count_params()
    final_train_loss = float(history.history["loss"][-1])
    final_train_acc = float(history.history["accuracy"][-1])
    final_val_loss = float(history.history["val_loss"][-1])
    final_val_acc = float(history.history["val_accuracy"][-1])

    print("\n=== Training Summary ===")
    print(f"Model name      : {args.model}")
    print(f"Dataset         : {dataset_name}")
    print(f"Epochs          : {args.epochs}")
    print(f"Batch size      : {args.batch_size}")
    print(f"Learning rate   : {args.lr}")
    print(f"Parameters      : {params}")
    print(f"Train loss/acc  : {final_train_loss:.4f} / {final_train_acc:.4f}")
    print(f"Val   loss/acc  : {final_val_loss:.4f} / {final_val_acc:.4f}")
    print(f"Test  loss/acc  : {test_loss:.4f} / {test_acc:.4f}")
    print(f"Model file      : {out_path}")
    print("========================\n")

    # Append JSON log
    log_entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "model_name": args.model,
        "dataset": dataset_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "params": int(params),
        "final_train_loss": final_train_loss,
        "final_train_acc": final_train_acc,
        "final_val_loss": final_val_loss,
        "final_val_acc": final_val_acc,
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "model_path": str(out_path),
    }

    log_path = ROOT / "training_results.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(f"[+] Training summary appended to {log_path}")


if __name__ == "__main__":
    main()

