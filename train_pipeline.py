import os
import cv2
import numpy as np
import tensorflow as tf
from config import (
    BATCH_SIZE, EPOCHS_STAGE1, EPOCHS_STAGE2, LEARNING_RATE,
    CONF_THRESHOLD, MIN_CONF_RATIO, OUTPUT_DIR, PSEUDO_MASK_DIR,
    STAGE1_MODEL_PATH, FINAL_MODEL_PATH,
    TRAIN_LABELED_IMG, TRAIN_LABELED_MASK, TRAIN_UNLABELED_IMG,
    VAL_IMG, VAL_MASK, TEST_IMG, TEST_MASK
)
from model import build_lightweight_unet
from utils import (
    load_dataset, compute_metrics, save_predictions_plot, create_dummy_dataset
)


def weighted_dice_ce_loss(y_true, y_pred, smooth=1e-6):
    y_true_int = tf.cast(tf.squeeze(y_true, axis=-1) if len(y_true.shape) == 4 else y_true, tf.int32)
    y_true_oh = tf.one_hot(y_true_int, depth=3)

    # 1. Class-weighted Cross-Entropy (heavily penalizes missing Anterior/Posterior lips)
    class_weights = tf.constant([0.2, 2.5, 2.5], dtype=tf.float32)
    pixel_weights = tf.reduce_sum(y_true_oh * class_weights, axis=-1)  # (batch, H, W)
    ce = tf.keras.losses.sparse_categorical_crossentropy(y_true_int, y_pred)
    weighted_ce = ce * pixel_weights

    # 2. Foreground-focused Multi-Class Dice Loss
    intersection = tf.reduce_sum(y_true_oh * y_pred, axis=[1, 2])
    union = tf.reduce_sum(y_true_oh + y_pred, axis=[1, 2])
    dice_per_class = (2.0 * intersection + smooth) / (union + smooth)

    dice_weights = tf.constant([0.1, 0.45, 0.45], dtype=tf.float32)
    weighted_dice_loss = 1.0 - tf.reduce_sum(dice_per_class * dice_weights, axis=-1)

    return weighted_ce + tf.reshape(weighted_dice_loss, (-1, 1, 1))


def augment_labeled_data(X, y):
    """Expands 50 labeled images to 200 using flips and brightness/contrast jitter."""
    X_flip = X[:, :, ::-1, :]
    y_flip = y[:, :, ::-1]

    X_bright = np.clip(X * 1.15 + 0.05, 0.0, 1.0)
    X_dark = np.clip(X * 0.85 - 0.03, 0.0, 1.0)

    X_aug = np.concatenate([X, X_flip, X_bright, X_dark], axis=0)
    y_aug = np.concatenate([y, y_flip, y, y], axis=0)

    idx = np.random.permutation(len(X_aug))
    return X_aug[idx], y_aug[idx]


def get_callbacks(model_save_path):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            model_save_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1
        ),
    ]


def compile_model(model):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=weighted_dice_ce_loss,
        metrics=["accuracy"],
    )
    return model


def generate_pseudo_labels(model, X_unlabeled, unlabeled_names):
    os.makedirs(PSEUDO_MASK_DIR, exist_ok=True)
    probs = model.predict(X_unlabeled, batch_size=BATCH_SIZE, verbose=1)

    max_probs = np.max(probs, axis=-1)
    pred_masks = np.argmax(probs, axis=-1)

    kept_images, kept_masks, kept_weights = [], [], []

    for i in range(len(X_unlabeled)):
        conf_mask = (max_probs[i] >= CONF_THRESHOLD).astype(np.float32)
        conf_ratio = np.mean(conf_mask)
        has_foreground = np.any(pred_masks[i] > 0)

        # Only keep pseudo-labels that are confident AND actually detect cervix tissue
        if conf_ratio >= MIN_CONF_RATIO and has_foreground:
            kept_images.append(X_unlabeled[i])
            kept_masks.append(pred_masks[i].astype(np.uint8))
            kept_weights.append(conf_mask)
            cv2.imwrite(
                os.path.join(PSEUDO_MASK_DIR, unlabeled_names[i]),
                pred_masks[i].astype(np.uint8)
            )

    print(f"Pseudo-labeling kept {len(kept_images)}/{len(X_unlabeled)} images "
          f"(threshold={CONF_THRESHOLD}, min_ratio={MIN_CONF_RATIO}).")

    if len(kept_images) == 0:
        return None, None, None

    return (
        np.array(kept_images, dtype=np.float32),
        np.array(kept_masks, dtype=np.uint8),
        np.array(kept_weights, dtype=np.float32),
    )


def evaluate_and_report(model, X_test, y_test, test_names, tag="Model"):
    probs = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(probs, axis=-1)

    unique, counts = np.unique(y_pred, return_counts=True)
    print(f"[{tag}] Predicted pixel counts by class:", dict(zip(unique.tolist(), counts.tolist())))

    pixel_acc, per_class_iou, mean_iou = compute_metrics(y_test, y_pred)

    print(f"\n========== {tag} Test Evaluation ==========")
    print(f"Pixel Accuracy : {pixel_acc * 100:.2f}%")
    for cls_name, iou in per_class_iou.items():
        print(f"IoU ({cls_name:<13}): {iou * 100:.2f}%")
    print(f"Mean IoU (mIoU): {mean_iou * 100:.2f}%")
    print("=============================================\n")

    save_predictions_plot(X_test, y_test, y_pred, test_names)
    return pixel_acc, per_class_iou, mean_iou


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(TRAIN_LABELED_IMG) or len(os.listdir(TRAIN_LABELED_IMG)) == 0:
        print("No dataset found in ./data/. Generating dummy dataset for demonstration...")
        create_dummy_dataset()

    # Load datasets
    X_train_lbl, y_train_lbl, _ = load_dataset(TRAIN_LABELED_IMG, TRAIN_LABELED_MASK)
    X_unlabeled, unlabeled_names = load_dataset(TRAIN_UNLABELED_IMG)
    X_val, y_val, _ = load_dataset(VAL_IMG, VAL_MASK)
    X_test, y_test, test_names = load_dataset(TEST_IMG, TEST_MASK)

    print("Unique mask classes in train:", np.unique(y_train_lbl))
    print(f"Loaded: {len(X_train_lbl)} labeled train | {len(X_unlabeled)} unlabeled train | "
          f"{len(X_val)} val | {len(X_test)} test")

    # Augment 50 labeled images -> 200 training images
    X_train_aug, y_train_aug = augment_labeled_data(X_train_lbl, y_train_lbl)

    # ---------------------------------------------------------
    # STAGE 1: Supervised Training on Labeled Data
    # ---------------------------------------------------------
    print(f"\n--- STAGE 1: Training U-Net on Augmented Labeled Data ({len(X_train_aug)} images) ---")
    model_stage1 = compile_model(build_lightweight_unet())
    model_stage1.fit(
        X_train_aug, y_train_aug,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS_STAGE1,
        callbacks=get_callbacks(STAGE1_MODEL_PATH),
    )

    best_stage1 = tf.keras.models.load_model(STAGE1_MODEL_PATH, compile=False)
    evaluate_and_report(best_stage1, X_test, y_test, test_names, tag="Stage 1 (Supervised)")

    # ---------------------------------------------------------
    # STAGE 2: Confidence-Based Pseudo-Labeling
    # ---------------------------------------------------------
    print("\n--- STAGE 2: Generating Confidence-Filtered Pseudo-Labels ---")
    X_pseudo, y_pseudo, w_pseudo = generate_pseudo_labels(best_stage1, X_unlabeled, unlabeled_names)

    if X_pseudo is None:
        print("No pseudo-labels passed the confidence threshold. Saving Stage 1 model.")
        best_stage1.save(FINAL_MODEL_PATH)
        return

    # Combine Augmented Labeled (weight=1.0) + Pseudo-Labeled (pixel-wise confidence weights)
    w_lbl = np.ones_like(y_train_aug, dtype=np.float32)
    X_combined = np.concatenate([X_train_aug, X_pseudo], axis=0)
    y_combined = np.concatenate([y_train_aug, y_pseudo], axis=0)
    w_combined = np.concatenate([w_lbl, w_pseudo], axis=0)

    idx = np.random.permutation(len(X_combined))
    X_combined, y_combined, w_combined = X_combined[idx], y_combined[idx], w_combined[idx]

    # ---------------------------------------------------------
    # STAGE 3: Semi-Supervised Retraining on Combined Dataset
    # ---------------------------------------------------------
    print(f"\n--- STAGE 3: Retraining U-Net on Combined Dataset ({len(X_combined)} images) ---")
    model_final = compile_model(build_lightweight_unet())
    model_final.fit(
        X_combined, y_combined,
        sample_weight=w_combined,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS_STAGE2,
        callbacks=get_callbacks(FINAL_MODEL_PATH),
    )

    best_final = tf.keras.models.load_model(FINAL_MODEL_PATH, compile=False)
    evaluate_and_report(best_final, X_test, y_test, test_names, tag="Stage 3 (Semi-Supervised)")
    print(f"Done! Final model saved to: {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    main()