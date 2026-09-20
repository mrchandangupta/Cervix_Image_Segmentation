"""
evaluate.py

Evaluates the final trained U-Net on the held-out test set:
    - Computes pixel accuracy and per-class IoU / mean IoU.
    - Plots original images, ground-truth masks, and predicted masks
      side by side using Matplotlib, saved to outputs/evaluation_results.png.

Run:
    python evaluate.py
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from dataset import IMG_SIZE, NUM_CLASSES, load_labeled_dataset

TEST_IMG_DIR = "data/test/images"
TEST_MASK_DIR = "data/test/masks"
MODEL_PATH = "models/unet_stage2_final.h5"
OUTPUT_DIR = "outputs"
OUTPUT_PLOT_PATH = os.path.join(OUTPUT_DIR, "evaluation_results.png")
OUTPUT_METRICS_CSV = os.path.join(OUTPUT_DIR, "test_metrics.csv")
NUM_SAMPLES_TO_PLOT = 5

CLASS_NAMES = ["Background", "Anterior Lip", "Posterior Lip"]
CLASS_COLORS = np.array(
    [
        [0, 0, 0],      # Background   - black
        [255, 0, 0],    # Anterior Lip - red
        [0, 0, 255],    # Posterior Lip - blue
    ],
    dtype=np.uint8,
)


def colorize_mask(mask_index_map):
    """Converts an (H, W) array of class indices into an (H, W, 3) RGB image."""
    return CLASS_COLORS[mask_index_map]


def pixel_accuracy(y_true_idx, y_pred_idx):
    """Overall fraction of correctly classified pixels across all samples."""
    correct = np.sum(y_true_idx == y_pred_idx)
    total = y_true_idx.size
    return correct / total


def mean_iou(y_true_idx, y_pred_idx, num_classes=NUM_CLASSES):
    """Computes IoU per class and returns (per_class_iou_list, mean_iou)."""
    ious = []
    for c in range(num_classes):
        true_c = (y_true_idx == c)
        pred_c = (y_pred_idx == c)
        intersection = np.logical_and(true_c, pred_c).sum()
        union = np.logical_or(true_c, pred_c).sum()
        iou = intersection / union if union > 0 else float("nan")
        ious.append(iou)
    valid_ious = [v for v in ious if not np.isnan(v)]
    m_iou = float(np.mean(valid_ious)) if valid_ious else float("nan")
    return ious, m_iou


def plot_predictions(images, true_masks_idx, pred_masks_idx, num_samples, save_path):
    """Plots [input image | ground truth | prediction] rows for a few samples."""
    num_samples = min(num_samples, len(images))
    fig, axes = plt.subplots(num_samples, 3, figsize=(9, 3 * num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, 3)

    for i in range(num_samples):
        axes[i, 0].imshow(images[i][..., ::-1])  # BGR -> RGB for display
        axes[i, 0].set_title("Input Image")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(colorize_mask(true_masks_idx[i]))
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(colorize_mask(pred_masks_idx[i]))
        axes[i, 2].set_title("Prediction")
        axes[i, 2].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"Saved evaluation plot to: {save_path}")


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train.py first."
        )

    print("Loading test dataset...")
    images, masks_onehot = load_labeled_dataset(
        TEST_IMG_DIR, TEST_MASK_DIR, IMG_SIZE, NUM_CLASSES
    )
    true_masks_idx = np.argmax(masks_onehot, axis=-1)  # (N, H, W)

    print(f"Loading model from {MODEL_PATH} ...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Running inference on test set...")
    predictions = model.predict(images, batch_size=8, verbose=1)
    pred_masks_idx = np.argmax(predictions, axis=-1)  # (N, H, W)

    # ----- Metrics -----
    acc = pixel_accuracy(true_masks_idx, pred_masks_idx)
    per_class_iou, m_iou = mean_iou(true_masks_idx, pred_masks_idx, NUM_CLASSES)

    print("\n===== Evaluation Results =====")
    print(f"Pixel Accuracy: {acc:.4f}")
    metrics_rows = []
    for name, iou in zip(CLASS_NAMES, per_class_iou):
        iou_str = f"{iou:.4f}" if not np.isnan(iou) else "N/A"
        print(f"IoU - {name}: {iou_str}")
        metrics_rows.append({"class": name, "iou": iou})
    print(f"Mean IoU: {m_iou:.4f}")

    metrics_rows.append({"class": "Pixel Accuracy", "iou": acc})
    metrics_rows.append({"class": "Mean IoU", "iou": m_iou})

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(OUTPUT_METRICS_CSV, index=False)
    print(f"Metrics saved to: {OUTPUT_METRICS_CSV}")

    # ----- Visualization -----
    plot_predictions(
        images, true_masks_idx, pred_masks_idx, NUM_SAMPLES_TO_PLOT, OUTPUT_PLOT_PATH
    )


if __name__ == "__main__":
    main()
