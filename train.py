"""
train.py

Full semi-supervised training pipeline for cervix image segmentation:

    Step 1: Train U-Net on the labeled images.
    Step 2: Use the trained model to predict pseudo-labels for the
            unlabeled images (via argmax over the softmax output).
    Step 3: Retrain the U-Net from scratch on the combined dataset:
            true-labeled + accepted pseudo-labeled images.

CHANGED to point at the real FUGC2025 dataset layout instead of the
synthetic data/ folder:

    fugc2025/
        train/
            labeled_data/images, labeled_data/labels
            unlabeled_data/images
        val/
            images, labels
        test/
            images, labels

Two things worth knowing about this switch:
  1. FUGC2025 ships its own official val/ split. USE_OFFICIAL_VAL_SPLIT
     below controls whether Step 1 uses that (recommended -- it's the
     rigorous choice) instead of carving a random val split out of the
     labeled training data.
  2. Pseudo-label generation (Step 2) now writes into PSEUDO_IMG_DIR /
     PSEUDO_MASK_DIR under a local `data/` folder rather than back into
     your OneDrive-synced fugc2025 folder, so training doesn't create
     thousands of new files inside a synced cloud directory.

Run:
    python train.py
"""

import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from model import build_unet
from dataset import (
    IMG_SIZE, NUM_CLASSES,
    load_labeled_dataset, load_unlabeled_images,
    save_pseudo_mask, train_val_split,
)

# ----------------------------------------------------------------------
# Config -- CHANGED: point at the real FUGC2025 dataset
# ----------------------------------------------------------------------
# Set this to wherever you synced/cloned fugc2025 on this machine.
DATA_ROOT = r"C:\Users\ShreyashGhuge\Downloads\Cervix_Image_Segmentation\fugc2025\fugc2025"
# ^ on macOS/Linux this would look like "/home/you/fugc2025/fugc2025"

LABELED_IMG_DIR = os.path.join(DATA_ROOT, "train", "labeled_data", "images")
LABELED_MASK_DIR = os.path.join(DATA_ROOT, "train", "labeled_data", "labels")
UNLABELED_IMG_DIR = os.path.join(DATA_ROOT, "train", "unlabeled_data", "images")

VAL_IMG_DIR = os.path.join(DATA_ROOT, "val", "images")
VAL_MASK_DIR = os.path.join(DATA_ROOT, "val", "labels")

# Use FUGC2025's own official val split instead of randomly carving one
# out of the labeled training data. Recommended: True.
USE_OFFICIAL_VAL_SPLIT = True

# Pseudo-labels are generated files -- keep them local, not inside the
# synced OneDrive dataset folder.
PSEUDO_IMG_DIR = "data/pseudo/images"
PSEUDO_MASK_DIR = "data/pseudo/masks"

MODEL_DIR = "models"
OUTPUT_DIR = "outputs"
STAGE1_MODEL_PATH = os.path.join(MODEL_DIR, "unet_stage1.h5")
STAGE2_MODEL_PATH = os.path.join(MODEL_DIR, "unet_stage2_final.h5")

BATCH_SIZE = 8
EPOCHS_STAGE1 = 30
EPOCHS_STAGE2 = 20
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.2  # only used if USE_OFFICIAL_VAL_SPLIT is False
SEED = 42

# Confidence threshold: a pseudo-label is only accepted if the model's
# average top-class softmax probability over the image is at or above
# this value. This filters out low-confidence, likely-wrong pseudo-masks
# instead of blindly trusting every prediction.
PSEUDO_CONFIDENCE_THRESHOLD = 0.60


def compile_model(model, lr=LEARNING_RATE):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_callbacks(checkpoint_path):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1
        ),
    ]


def save_history_csv(history, filename):
    """Saves Keras training history to a CSV file using pandas."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.DataFrame(history.history)
    df.index.name = "epoch"
    out_path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(out_path)
    print(f"Training history saved to: {out_path}")


def step1_train_on_labeled_data():
    """Trains a fresh U-Net on the labeled images only."""
    print("\n===== STEP 1: Training on labeled images =====")
    os.makedirs(MODEL_DIR, exist_ok=True)

    images, masks = load_labeled_dataset(
        LABELED_IMG_DIR, LABELED_MASK_DIR, IMG_SIZE, NUM_CLASSES
    )
    print(f"Loaded labeled dataset: images={images.shape}, masks={masks.shape}")

    if USE_OFFICIAL_VAL_SPLIT:
        X_train, y_train = images, masks
        X_val, y_val = load_labeled_dataset(
            VAL_IMG_DIR, VAL_MASK_DIR, IMG_SIZE, NUM_CLASSES
        )
        print(f"Using official val split: images={X_val.shape}")
    else:
        X_train, X_val, y_train, y_val = train_val_split(
            images, masks, val_split=VAL_SPLIT, seed=SEED
        )

    model = build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES)
    model = compile_model(model)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS_STAGE1,
        callbacks=get_callbacks(STAGE1_MODEL_PATH),
        verbose=1,
    )

    model.save(STAGE1_MODEL_PATH)
    save_history_csv(history, "stage1_training_history.csv")
    print(f"Stage 1 model saved to: {STAGE1_MODEL_PATH}")
    return model


def step2_generate_pseudo_labels(model):
    """
    Uses the stage-1 model to predict masks for all unlabeled images.
    Confident predictions are saved as pseudo-label (image, mask) pairs
    into data/pseudo/, in the same format as the true labeled dataset.
    """
    print("\n===== STEP 2: Generating pseudo-labels for unlabeled images =====")
    os.makedirs(PSEUDO_IMG_DIR, exist_ok=True)
    os.makedirs(PSEUDO_MASK_DIR, exist_ok=True)

    images, paths = load_unlabeled_images(UNLABELED_IMG_DIR, IMG_SIZE)
    print(f"Loaded {len(images)} unlabeled images for pseudo-labeling.")

    predictions = model.predict(images, batch_size=BATCH_SIZE, verbose=1)
    # predictions shape: (N, H, W, NUM_CLASSES) -- softmax probabilities

    num_accepted = 0
    for i, (pred, path) in enumerate(zip(predictions, paths)):
        # Average top-class probability across all pixels = confidence score
        confidence = float(np.mean(np.max(pred, axis=-1)))

        if confidence < PSEUDO_CONFIDENCE_THRESHOLD:
            continue  # skip low-confidence pseudo-labels

        pseudo_mask = np.argmax(pred, axis=-1).astype(np.uint8)  # (H, W) in {0,1,2}

        # NOTE: always write pseudo masks as .png regardless of the source
        # image's extension (e.g. .jpg), since masks must stay lossless.
        stem = os.path.splitext(os.path.basename(path))[0]
        out_img_path = os.path.join(PSEUDO_IMG_DIR, f"{stem}.png")
        out_mask_path = os.path.join(PSEUDO_MASK_DIR, f"{stem}.png")

        # Save the (resized, denormalized) image alongside its pseudo-mask
        resized_img_uint8 = (images[i] * 255.0).astype(np.uint8)
        cv2.imwrite(out_img_path, resized_img_uint8)
        save_pseudo_mask(pseudo_mask, out_mask_path)

        num_accepted += 1

    print(
        f"Accepted {num_accepted}/{len(images)} pseudo-labels "
        f"(confidence >= {PSEUDO_CONFIDENCE_THRESHOLD})."
    )
    return num_accepted


def step3_retrain_on_combined_data():
    """
    Retrains a fresh U-Net from scratch on the combined dataset:
    the originally labeled images + all accepted pseudo-labeled images.
    """
    print("\n===== STEP 3: Retraining on combined (true + pseudo) dataset =====")

    true_images, true_masks = load_labeled_dataset(
        LABELED_IMG_DIR, LABELED_MASK_DIR, IMG_SIZE, NUM_CLASSES
    )
    pseudo_images, pseudo_masks = load_labeled_dataset(
        PSEUDO_IMG_DIR, PSEUDO_MASK_DIR, IMG_SIZE, NUM_CLASSES
    )

    combined_images = np.concatenate([true_images, pseudo_images], axis=0)
    combined_masks = np.concatenate([true_masks, pseudo_masks], axis=0)
    print(
        f"Combined dataset size: {combined_images.shape[0]} images "
        f"({true_images.shape[0]} true + {pseudo_images.shape[0]} pseudo)."
    )

    if USE_OFFICIAL_VAL_SPLIT:
        X_train, y_train = combined_images, combined_masks
        X_val, y_val = load_labeled_dataset(
            VAL_IMG_DIR, VAL_MASK_DIR, IMG_SIZE, NUM_CLASSES
        )
    else:
        X_train, X_val, y_train, y_val = train_val_split(
            combined_images, combined_masks, val_split=VAL_SPLIT, seed=SEED
        )

    model = build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES)
    model = compile_model(model)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS_STAGE2,
        callbacks=get_callbacks(STAGE2_MODEL_PATH),
        verbose=1,
    )

    model.save(STAGE2_MODEL_PATH)
    save_history_csv(history, "stage2_training_history.csv")
    print(f"Final model saved to: {STAGE2_MODEL_PATH}")
    return model


def main():
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    stage1_model = step1_train_on_labeled_data()
    num_pseudo = step2_generate_pseudo_labels(stage1_model)

    if num_pseudo == 0:
        print(
            "No pseudo-labels were accepted; skipping Step 3. "
            "Consider lowering PSEUDO_CONFIDENCE_THRESHOLD."
        )
        return

    step3_retrain_on_combined_data()
    print("\nTraining pipeline complete.")


if __name__ == "__main__":
    main()
