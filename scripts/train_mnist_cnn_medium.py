#!/usr/bin/env python3

import os
import sys
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Ensure project root (containing `models`) is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import tensorflow as tf
from tensorflow.keras import optimizers, losses
from tensorflow.keras.datasets import mnist

tf.keras.backend.set_floatx("float64")

from models.cnn_models import build_mnist_cnn_medium


def main():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalize and reshape to (H, W, C)
    x_train = x_train.astype("float64") / 255.0
    x_test = x_test.astype("float64") / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    num_classes = 10

    model = build_mnist_cnn_medium(input_shape=(28, 28, 1), num_classes=num_classes, use_softmax=False)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss=losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    print("[+] Training mnist_cnn_medium...")
    model.fit(
        x_train,
        y_train,
        batch_size=128,
        epochs=5,
        validation_data=(x_test, y_test),
        verbose=2,
    )

    os.makedirs("models/cnn", exist_ok=True)
    out_path = os.path.join("models", "cnn", "mnist_cnn_medium.h5")
    model.save(out_path)
    print(f"[+] Saved trained mnist_cnn_medium to {out_path}")


if __name__ == "__main__":
    main()

