import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from config import (
    IMG_SIZE, NUM_CLASSES, CLASS_NAMES, CLASS_COLORS,
    TRAIN_LABELED_IMG, TRAIN_LABELED_MASK, TRAIN_UNLABELED_IMG,
    VAL_IMG, VAL_MASK, TEST_IMG, TEST_MASK, VIS_DIR
)


def load_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def load_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

    # Auto-handle masks saved as {0, 128, 255} instead of {0, 1, 2}
    if mask.max() > 2:
        unique_vals = sorted(np.unique(mask))
        remapped = np.zeros_like(mask, dtype=np.uint8)
        for idx, val in enumerate(unique_vals[:NUM_CLASSES]):
            remapped[mask == val] = idx
        mask = remapped

    return np.clip(mask, 0, NUM_CLASSES - 1).astype(np.uint8)


def load_dataset(img_dir, mask_dir=None):
    img_files = sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    images, masks, names = [], [], []

    for fname in img_files:
        img_path = os.path.join(img_dir, fname)
        images.append(load_image(img_path))
        names.append(fname)

        if mask_dir is not None:
            mask_path = os.path.join(mask_dir, fname)
            if not os.path.exists(mask_path):
                # Fallback if image is .jpg and mask is .png
                base = os.path.splitext(fname)[0]
                mask_path = os.path.join(mask_dir, base + ".png")
            masks.append(load_mask(mask_path))

    images = np.array(images, dtype=np.float32)
    if mask_dir is not None:
        return images, np.array(masks, dtype=np.uint8), names
    return images, names


def mask_to_rgb(mask):
    rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for cls_id, color in CLASS_COLORS.items():
        rgb[mask == cls_id] = color
    return rgb


def overlay_mask(image_float, mask, alpha=0.45):
    img_uint8 = (image_float * 255).astype(np.uint8)
    color_mask = mask_to_rgb(mask)
    blended = cv2.addWeighted(img_uint8, 1.0 - alpha, color_mask, alpha, 0)
    # Keep background pixels un-darkened
    blended[mask == 0] = img_uint8[mask == 0]
    return blended


def compute_metrics(y_true, y_pred):
    """Computes Pixel Accuracy, Per-Class IoU, and Mean IoU."""
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    pixel_acc = np.mean(y_true == y_pred)
    per_class_iou = {}

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        intersection = np.sum((y_true == cls_id) & (y_pred == cls_id))
        union = np.sum((y_true == cls_id) | (y_pred == cls_id))
        iou = (intersection / union) if union > 0 else float("nan")
        per_class_iou[cls_name] = iou

    mean_iou = np.nanmean(list(per_class_iou.values()))
    return pixel_acc, per_class_iou, mean_iou


def save_predictions_plot(images, y_true, y_pred, filenames, save_dir=VIS_DIR, max_samples=5):
    os.makedirs(save_dir, exist_ok=True)
    n = min(len(images), max_samples)

    for i in range(n):
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].imshow(images[i])
        axes[0].set_title(f"Ultrasound: {filenames[i]}")

        axes[1].imshow(mask_to_rgb(y_true[i]))
        axes[1].set_title("Ground Truth Mask")

        axes[2].imshow(mask_to_rgb(y_pred[i]))
        axes[2].set_title("Predicted Mask")

        axes[3].imshow(overlay_mask(images[i], y_pred[i]))
        axes[3].set_title("Predicted Overlay")

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"val_sample_{i+1}.png"), dpi=150)
        plt.close(fig)


def create_dummy_dataset(n_labeled=12, n_unlabeled=20, n_val=6, n_test=6):
    """Generates synthetic ultrasound-like images & 3-class masks for quick testing."""
    folders = [
        TRAIN_LABELED_IMG, TRAIN_LABELED_MASK, TRAIN_UNLABELED_IMG,
        VAL_IMG, VAL_MASK, TEST_IMG, TEST_MASK
    ]
    for f in folders:
        os.makedirs(f, exist_ok=True)

    def make_sample(idx, img_dir, mask_dir=None):
        img = np.random.normal(40, 20, (IMG_SIZE, IMG_SIZE)).clip(0, 255).astype(np.uint8)
        mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

        # Synthetic Anterior Lip (class 1) and Posterior Lip (class 2)
        cx, cy = IMG_SIZE // 2 + np.random.randint(-20, 20), IMG_SIZE // 2 + np.random.randint(-20, 20)
        cv2.ellipse(mask, (cx, cy - 25), (60, 22), 0, 0, 360, 1, -1)
        cv2.ellipse(mask, (cx, cy + 25), (60, 22), 0, 0, 360, 2, -1)

        img[mask == 1] = np.clip(img[mask == 1] + 90, 0, 255)
        img[mask == 2] = np.clip(img[mask == 2] + 60, 0, 255)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        fname = f"{idx:04d}.png"
        cv2.imwrite(os.path.join(img_dir, fname), img_rgb)
        if mask_dir:
            cv2.imwrite(os.path.join(mask_dir, fname), mask)

    for i in range(n_labeled):
        make_sample(i, TRAIN_LABELED_IMG, TRAIN_LABELED_MASK)
    for i in range(n_unlabeled):
        make_sample(i, TRAIN_UNLABELED_IMG, None)
    for i in range(n_val):
        make_sample(i, VAL_IMG, VAL_MASK)
    for i in range(n_test):
        make_sample(i, TEST_IMG, TEST_MASK)

    print("Dummy dataset created in ./data/. Replace with your FUGC dataset when ready.")