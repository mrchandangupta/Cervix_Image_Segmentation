"""
model.py

A simple, lightweight 2D U-Net for multi-class semantic segmentation,
built using standard tf.keras layers only (no custom layers or wrappers).

Input:  (128, 128, 3)  RGB image, normalized to [0, 1]
Output: (128, 128, 3)  per-pixel class probabilities (softmax),
                       one channel per class:
                           0 - Background
                           1 - Anterior Lip
                           2 - Posterior Lip
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def conv_block(x, filters, name):
    """Two stacked (Conv2D -> BatchNorm -> ReLU) layers."""
    x = layers.Conv2D(filters, 3, padding="same", name=f"{name}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_relu1")(x)

    x = layers.Conv2D(filters, 3, padding="same", name=f"{name}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.Activation("relu", name=f"{name}_relu2")(x)
    return x


def build_unet(input_shape=(128, 128, 3), num_classes=3, base_filters=16):
    """
    Builds a compact U-Net with 4 downsampling / 4 upsampling stages.

    Args:
        input_shape: (H, W, C) of the input images.
        num_classes: number of output segmentation classes.
        base_filters: number of filters in the first encoder block. This is
            doubled at each downsampling stage. Kept small (16) to keep the
            model lightweight and fast to train on a small dataset.

    Returns:
        A compiled-ready tf.keras.Model (not compiled yet).
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # ----------------- Encoder -----------------
    c1 = conv_block(inputs, base_filters, "enc1")            # 128x128
    p1 = layers.MaxPooling2D(2, name="pool1")(c1)             # 64x64

    c2 = conv_block(p1, base_filters * 2, "enc2")             # 64x64
    p2 = layers.MaxPooling2D(2, name="pool2")(c2)             # 32x32

    c3 = conv_block(p2, base_filters * 4, "enc3")             # 32x32
    p3 = layers.MaxPooling2D(2, name="pool3")(c3)             # 16x16

    c4 = conv_block(p3, base_filters * 8, "enc4")             # 16x16
    p4 = layers.MaxPooling2D(2, name="pool4")(c4)             # 8x8

    # ----------------- Bottleneck -----------------
    bn = conv_block(p4, base_filters * 16, "bottleneck")      # 8x8

    # ----------------- Decoder -----------------
    u4 = layers.Conv2DTranspose(
        base_filters * 8, 2, strides=2, padding="same", name="upconv4"
    )(bn)                                                       # 16x16
    u4 = layers.Concatenate(name="concat4")([u4, c4])
    d4 = conv_block(u4, base_filters * 8, "dec4")

    u3 = layers.Conv2DTranspose(
        base_filters * 4, 2, strides=2, padding="same", name="upconv3"
    )(d4)                                                       # 32x32
    u3 = layers.Concatenate(name="concat3")([u3, c3])
    d3 = conv_block(u3, base_filters * 4, "dec3")

    u2 = layers.Conv2DTranspose(
        base_filters * 2, 2, strides=2, padding="same", name="upconv2"
    )(d3)                                                       # 64x64
    u2 = layers.Concatenate(name="concat2")([u2, c2])
    d2 = conv_block(u2, base_filters * 2, "dec2")

    u1 = layers.Conv2DTranspose(
        base_filters, 2, strides=2, padding="same", name="upconv1"
    )(d2)                                                       # 128x128
    u1 = layers.Concatenate(name="concat1")([u1, c1])
    d1 = conv_block(u1, base_filters, "dec1")

    # ----------------- Output -----------------
    outputs = layers.Conv2D(
        num_classes, 1, activation="softmax", name="output_mask"
    )(d1)

    model = models.Model(inputs, outputs, name="lightweight_unet")
    return model


if __name__ == "__main__":
    # Quick sanity check when running this file directly.
    model = build_unet()
    model.summary()
