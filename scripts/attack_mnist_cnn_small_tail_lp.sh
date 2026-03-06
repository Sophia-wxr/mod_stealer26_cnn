#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="models/cnn/mnist_cnn_small.h5"

if [ ! -f "$MODEL_PATH" ]; then
  echo "[!] CNN model not found at $MODEL_PATH"
  echo "    Please train it first with:"
  echo "    python scripts/train_mnist_cnn_small.py"
  exit 1
fi

echo "[+] Attacking Flatten+Dense tail of mnist_cnn_small (LP backend)..."

python model_stealer.py \
  --attack \
  --layer 0 \
  --iterations 256 \
  --bound 128 \
  --cnn-model-dense-tail "$MODEL_PATH"

