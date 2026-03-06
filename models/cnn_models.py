"""
CNN model definitions for the mod_stealer26_cnn project.

All models use ReLU activations (and an optional softmax at the last layer if desired
by the caller). They are intentionally kept relatively small to make model-stealing
attacks feasible within a reasonable time budget (targeting <= ~1 hour per model
under typical experimental conditions and hardware similar to that used for the
original DNN attacks).

Models provided:
    - build_mnist_cnn_small
    - build_mnist_cnn_medium
    - build_cifar10_cnn_small
    - build_cifar10_cnn_medium
    - build_cifar10_resnet20_tiny
"""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models


InputShape = Tuple[int, int, int]


def _maybe_add_softmax(model: tf.keras.Model, use_softmax: bool) -> tf.keras.Model:
    """Optionally wrap the logits layer with a softmax for probability outputs."""
    if not use_softmax:
        return model
    x = model.output
    x = layers.Activation("softmax", name="softmax")(x)
    return models.Model(inputs=model.input, outputs=x, name=model.name + "_softmax")


def build_mnist_cnn_small(
    input_shape: InputShape = (28, 28, 1),
    num_classes: int = 10,
    use_softmax: bool = False,
) -> tf.keras.Model:
    """
    Very small CNN for MNIST.

    Architecture (no pooling):
        Conv2D(16, 3x3, padding="same", strides=2) + ReLU
        Flatten
        Dense(64) + ReLU
        Dense(num_classes)
    """
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(16, (3, 3), strides=2, padding="same", activation="relu", name="conv1")(inputs)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(64, activation="relu", name="fc1")(x)
    logits = layers.Dense(num_classes, name="logits")(x)

    model = models.Model(inputs=inputs, outputs=logits, name="mnist_cnn_small")
    return _maybe_add_softmax(model, use_softmax)


def build_mnist_cnn_medium(
    input_shape: InputShape = (28, 28, 1),
    num_classes: int = 10,
    use_softmax: bool = False,
) -> tf.keras.Model:
    """
    Medium-size CNN for MNIST.

    Architecture (no pooling):
        Conv2D(32, 3x3, padding="same") + ReLU
        Conv2D(32, 3x3, padding="same", strides=2) + ReLU
        Conv2D(64, 3x3, padding="same") + ReLU
        Conv2D(64, 3x3, padding="same", strides=2) + ReLU
        Flatten
        Dense(128) + ReLU
        Dense(num_classes)
    """
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(inputs)
    x = layers.Conv2D(32, (3, 3), strides=2, padding="same", activation="relu", name="conv2")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.Conv2D(64, (3, 3), strides=2, padding="same", activation="relu", name="conv4")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation="relu", name="fc1")(x)
    logits = layers.Dense(num_classes, name="logits")(x)

    model = models.Model(inputs=inputs, outputs=logits, name="mnist_cnn_medium")
    return _maybe_add_softmax(model, use_softmax)


def build_cifar10_cnn_small(
    input_shape: InputShape = (32, 32, 3),
    num_classes: int = 10,
    use_softmax: bool = False,
) -> tf.keras.Model:
    """
    Small CNN for CIFAR10.

    Architecture (no pooling):
        Conv2D(32, 3x3, padding="same", strides=2) + ReLU
        Conv2D(64, 3x3, padding="same", strides=2) + ReLU
        Flatten
        Dense(128) + ReLU
        Dense(num_classes)
    """
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), strides=2, padding="same", activation="relu", name="conv1")(inputs)
    x = layers.Conv2D(64, (3, 3), strides=2, padding="same", activation="relu", name="conv2")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation="relu", name="fc1")(x)
    logits = layers.Dense(num_classes, name="logits")(x)

    model = models.Model(inputs=inputs, outputs=logits, name="cifar10_cnn_small")
    return _maybe_add_softmax(model, use_softmax)


def build_cifar10_cnn_medium(
    input_shape: InputShape = (32, 32, 3),
    num_classes: int = 10,
    use_softmax: bool = False,
) -> tf.keras.Model:
    """
    Medium-size VGG-style CNN for CIFAR10.

    Architecture (no pooling):
        Conv2D(32, 3x3, padding="same") + ReLU
        Conv2D(32, 3x3, padding="same", strides=2) + ReLU
        Conv2D(64, 3x3, padding="same") + ReLU
        Conv2D(64, 3x3, padding="same", strides=2) + ReLU
        Flatten
        Dense(256) + ReLU
        Dense(num_classes)
    """
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(inputs)
    x = layers.Conv2D(32, (3, 3), strides=2, padding="same", activation="relu", name="conv2")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.Conv2D(64, (3, 3), strides=2, padding="same", activation="relu", name="conv4")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(256, activation="relu", name="fc1")(x)
    logits = layers.Dense(num_classes, name="logits")(x)

    model = models.Model(inputs=inputs, outputs=logits, name="cifar10_cnn_medium")
    return _maybe_add_softmax(model, use_softmax)


def _residual_block(
    x: tf.Tensor,
    filters: int,
    stride: int,
    block_name: str,
) -> tf.Tensor:
    """
    Basic residual block used in the tiny ResNet-20–style CNN.

    If stride != 1, a 1x1 convolution is applied to the shortcut to match
    spatial dimensions and channel count.
    """
    shortcut = x

    y = layers.Conv2D(
        filters,
        (3, 3),
        strides=stride,
        padding="same",
        use_bias=False,
        activation=None,
        name=f"{block_name}_conv1",
    )(x)
    y = layers.BatchNormalization(name=f"{block_name}_bn1")(y)
    y = layers.Activation("relu", name=f"{block_name}_relu1")(y)

    y = layers.Conv2D(
        filters,
        (3, 3),
        strides=1,
        padding="same",
        use_bias=False,
        activation=None,
        name=f"{block_name}_conv2",
    )(y)
    y = layers.BatchNormalization(name=f"{block_name}_bn2")(y)

    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters,
            (1, 1),
            strides=stride,
            padding="same",
            use_bias=False,
            activation=None,
            name=f"{block_name}_shortcut_conv",
        )(shortcut)
        shortcut = layers.BatchNormalization(name=f"{block_name}_shortcut_bn")(shortcut)

    y = layers.Add(name=f"{block_name}_add")([shortcut, y])
    y = layers.Activation("relu", name=f"{block_name}_relu2")(y)
    return y


def build_cifar10_resnet20_tiny(
    input_shape: InputShape = (32, 32, 3),
    num_classes: int = 10,
    use_softmax: bool = False,
) -> tf.keras.Model:
    """
    Tiny ResNet-20–style CNN for CIFAR10.

    This is a small residual network intended to keep the parameter count
    around a few hundred thousand, suitable for attack experiments.
    """
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(
        16, (3, 3), strides=1, padding="same", use_bias=False, activation=None, name="conv1"
    )(inputs)
    x = layers.BatchNormalization(name="conv1_bn")(x)
    x = layers.Activation("relu", name="conv1_relu")(x)

    # Stage 1: 3 blocks with 16 filters
    for i in range(3):
        x = _residual_block(x, filters=16, stride=1, block_name=f"stage1_block{i+1}")

    # Stage 2: 3 blocks with 32 filters (first block downsamples)
    x = _residual_block(x, filters=32, stride=2, block_name="stage2_block1")
    for i in range(1, 3):
        x = _residual_block(x, filters=32, stride=1, block_name=f"stage2_block{i+1}")

    # Stage 3: 3 blocks with 64 filters (first block downsamples)
    x = _residual_block(x, filters=64, stride=2, block_name="stage3_block1")
    for i in range(1, 3):
        x = _residual_block(x, filters=64, stride=1, block_name=f"stage3_block{i+1}")

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    logits = layers.Dense(num_classes, name="logits")(x)

    model = models.Model(inputs=inputs, outputs=logits, name="cifar10_resnet20_tiny")
    return _maybe_add_softmax(model, use_softmax)

