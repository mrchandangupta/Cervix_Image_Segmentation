"""
dataset.py

Simple, dependency-light data loading and preprocessing utilities for the
cervix segmentation project. Uses OpenCV for image I/O and NumPy for array
operations, wrapped in plain functions (no custom Dataset classes needed).

CHANGED (to support the real FUGC2025 dataset alongside the synthetic one):
  - _sorted_paths now accepts multiple glob patterns (png/jpg/jpeg), since
    real datasets aren't guaranteed to be .png like the synthetic generator.
  - load_labeled_dataset now pairs images/masks by matching filename STEM
    (name without extension) instead of blindly zipping two sorted lists.
    This prevents silent image/mask mismatches if a file is missing on
    either side or the two folders aren't in perfectly identical order.
"""

import os
import glob
import numpy as np
import cv2

IMG_SIZE = 128
NUM_CLASSES = 3

# Extensions to look for, in priority order. Synthetic data is .png;
# real datasets sometimes ship .jpg/.jpeg for images.
IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg")
MASK_EXTENSIONS = ("*.png",)  # masks/labels should stay lossless -> png only


def _sorted_paths(folder, patterns=IMAGE_EXTENSIONS):
    """Returns all files under `folder` matching any of `patterns`, sorted."""
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(os.path.join(folder, pattern)))
    return sorted(paths)


def _stem(path):
    """Filename without directory or extension, used as the pairing key."""
    return os.path.splitext(os.path.basename(path))[0]


def load_image(path, img_size=IMG_SIZE):
    """Loads an RGB image, resizes it, and normalizes pixel values to [0, 1]."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    return img


def load_mask(path, img_size=IMG_SIZE, num_classes=NUM_CLASSES):
    """
    Loads a single-channel mask (pixel values in {0, 1, 2}), resizes it with
    nearest-neighbor interpolation (so no new/blended class values are
    invented), and one-hot encodes it into shape (H, W, num_classes).
    """
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    mask = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
    mask = np.clip(mask, 0, num_classes - 1)  # safety clamp against bad pixel values
    one_hot = np.eye(num_classes, dtype=np.float32)[mask]
    return one_hot


def load_labeled_dataset(images_dir, masks_dir, img_size=IMG_SIZE,
                          num_classes=NUM_CLASSES, strict=True):
    """
    Loads all image/mask pairs from the given directories, paired by
    matching FILENAME STEM (e.g. "0001.png" <-> "0001.png", or even
    "0001.jpg" <-> "0001.png" -- extensions don't have to match).

    Args:
        strict: if True (default), raises on any image with no matching
            mask, or any mask with no matching image. If False, silently
            drops unmatched files and prints a warning instead -- useful
            for messy real-world datasets you're still exploring.

    Returns:
        images: np.ndarray of shape (N, H, W, 3)
        masks:  np.ndarray of shape (N, H, W, num_classes)  (one-hot encoded)
    """
    image_paths = _sorted_paths(images_dir, IMAGE_EXTENSIONS)
    mask_paths = _sorted_paths(masks_dir, MASK_EXTENSIONS)

    if len(image_paths) == 0:
        raise ValueError(f"No images found in {images_dir}")
    if len(mask_paths) == 0:
        raise ValueError(f"No masks found in {masks_dir}")

    image_by_stem = {_stem(p): p for p in image_paths}
    mask_by_stem = {_stem(p): p for p in mask_paths}

    common_stems = sorted(set(image_by_stem) & set(mask_by_stem))
    missing_masks = sorted(set(image_by_stem) - set(mask_by_stem))
    missing_images = sorted(set(mask_by_stem) - set(image_by_stem))

    if missing_masks or missing_images:
        msg = (
            f"Filename mismatch between {images_dir} and {masks_dir}: "
            f"{len(missing_masks)} image(s) with no matching mask "
            f"(e.g. {missing_masks[:3]}), "
            f"{len(missing_images)} mask(s) with no matching image "
            f"(e.g. {missing_images[:3]})."
        )
        if strict:
            raise ValueError(msg + " Pass strict=False to skip and continue.")
        else:
            print(f"WARNING: {msg} Skipping unmatched files.")

    if len(common_stems) == 0:
        raise ValueError(
            f"No matching image/mask filename pairs found between "
            f"{images_dir} and {masks_dir}."
        )

    images, masks = [], []
    for stem in common_stems:
        images.append(load_image(image_by_stem[stem], img_size))
        masks.append(load_mask(mask_by_stem[stem], img_size, num_classes))

    return np.array(images, dtype=np.float32), np.array(masks, dtype=np.float32)


def load_unlabeled_images(images_dir, img_size=IMG_SIZE):
    """
    Loads only images (no masks) along with their file paths. Used for
    generating pseudo-labels on the unlabeled portion of the dataset.

    Returns:
        images: np.ndarray of shape (N, H, W, 3)
        paths:  list[str] of the corresponding file paths (same order)
    """
    image_paths = _sorted_paths(images_dir, IMAGE_EXTENSIONS)
    if len(image_paths) == 0:
        raise ValueError(f"No images found in {images_dir}")

    images = [load_image(p, img_size) for p in image_paths]
    return np.array(images, dtype=np.float32), image_paths


def save_pseudo_mask(pred_mask, out_path):
    """
    Saves a predicted class-index mask (H, W) with values {0, 1, 2} as a
    single-channel PNG, in exactly the same format as ground-truth masks.
    """
    cv2.imwrite(out_path, pred_mask.astype(np.uint8))


def train_val_split(images, masks, val_split=0.2, seed=42):
    """
    Simple, dependency-free train/validation split (avoids requiring
    scikit-learn). Shuffles deterministically using the given seed.

    Returns:
        X_train, X_val, y_train, y_val
    """
    n = len(images)
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n)

    val_size = max(1, int(n * val_split))
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    return images[train_idx], images[val_idx], masks[train_idx], masks[val_idx]