import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from config import IMG_SIZE, NUM_CLASSES


def conv_block(x, filters, dropout_rate=0.15):
    reg = regularizers.l2(1e-4)

    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = layers.GroupNormalization(groups=8)(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = layers.GroupNormalization(groups=8)(x)
    x = layers.ReLU()(x)

    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)
    return x


def build_lightweight_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = conv_block(inputs, 16, dropout_rate=0.1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, 32, dropout_rate=0.15)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, 64, dropout_rate=0.2)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    # Bottleneck (kept lightweight for 50-image regime)
    bn = conv_block(p3, 128, dropout_rate=0.3)

    # Decoder
    u3 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding="same")(bn)
    u3 = layers.Concatenate()([u3, c3])
    d3 = conv_block(u3, 64, dropout_rate=0.2)

    u2 = layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding="same")(d3)
    u2 = layers.Concatenate()([u2, c2])
    d2 = conv_block(u2, 32, dropout_rate=0.15)

    u1 = layers.Conv2DTranspose(16, (2, 2), strides=(2, 2), padding="same")(d2)
    u1 = layers.Concatenate()([u1, c1])
    d1 = conv_block(u1, 16, dropout_rate=0.0)

    outputs = layers.Conv2D(num_classes, (1, 1), activation="softmax")(d1)
    return models.Model(inputs, outputs, name="Lightweight_UNet_Cervix")