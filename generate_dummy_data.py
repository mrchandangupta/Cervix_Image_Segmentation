"""
generate_dummy_data.py

Generates a synthetic dataset that mimics the structure of a cervix image
segmentation dataset. This allows the rest of the project to run end-to-end
without needing to download real medical imaging data.

Classes:
    0 - Background
    1 - Anterior Lip
    2 - Posterior Lip

Directory layout created:
    data/
        labeled/images/   -> 50 RGB images  (used for supervised training)
        labeled/masks/    -> 50 grayscale masks (pixel values 0, 1, 2)
        unlabeled/images/ -> 450 RGB images (no masks, used for pseudo-labeling)
        test/images/      -> 20 RGB images  (held out for evaluation)
        test/masks/       -> 20 grayscale masks (ground truth, evaluation only)
"""

import os
import numpy as np
import cv2

IMG_SIZE = 128
NUM_LABELED = 50
NUM_UNLABELED = 450
NUM_TEST = 20

DATA_DIR = "data"
SEED = 42

np.random.seed(SEED)


def make_dirs():
    """Creates the full directory tree needed by the project."""
    dirs = [
        os.path.join(DATA_DIR, "labeled", "images"),
        os.path.join(DATA_DIR, "labeled", "masks"),
        os.path.join(DATA_DIR, "unlabeled", "images"),
        os.path.join(DATA_DIR, "test", "images"),
        os.path.join(DATA_DIR, "test", "masks"),
        os.path.join(DATA_DIR, "pseudo", "images"),
        os.path.join(DATA_DIR, "pseudo", "masks"),
        "models",
        "outputs",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def generate_synthetic_pair(img_size=IMG_SIZE):
    """
    Generates one synthetic cervix-like image and its segmentation mask.

    The synthetic "cervix" is modeled as a large circle (the cervix region)
    split into two halves by a randomly angled diameter:
        - one half = Anterior Lip  (class 1)
        - other half = Posterior Lip (class 2)
    Everything outside the circle is Background (class 0).

    Random noise, a specular highlight, and slight blur are added so the
    image is not a trivial, perfectly clean input.
    """
    # --- Base background (soft pinkish tissue-like color with noise) ---
    base_color = np.array([180, 130, 130], dtype=np.uint8)  # BGR
    image = np.ones((img_size, img_size, 3), dtype=np.uint8) * base_color
    noise = np.random.randint(-15, 15, (img_size, img_size, 3))
    image = np.clip(image.astype(np.int32) + noise, 0, 255).astype(np.uint8)

    mask = np.zeros((img_size, img_size), dtype=np.uint8)

    # --- Random cervix circle parameters ---
    center_x = np.random.randint(int(img_size * 0.4), int(img_size * 0.6))
    center_y = np.random.randint(int(img_size * 0.4), int(img_size * 0.6))
    radius = np.random.randint(int(img_size * 0.25), int(img_size * 0.4))
    center = (center_x, center_y)

    # Draw the full cervix disk with a darker, more saturated color
    cervix_color = (100, 60, 160)  # BGR
    cv2.circle(image, center, radius, cervix_color, -1)

    # Random split angle dividing the circle into anterior/posterior lips
    angle = np.random.uniform(0, 180)
    axes = (radius, radius)

    # Anterior lip: one half of the circle (class 1)
    cv2.ellipse(mask, center, axes, angle, 0, 180, 1, -1)
    # Posterior lip: other half of the circle (class 2)
    cv2.ellipse(mask, center, axes, angle, 180, 360, 2, -1)

    # Restrict mask strictly to inside the circle
    circle_mask = np.zeros((img_size, img_size), dtype=np.uint8)
    cv2.circle(circle_mask, center, radius, 1, -1)
    mask = mask * circle_mask

    # Slightly recolor anterior/posterior halves in the image for realism
    anterior_pixels = mask == 1
    posterior_pixels = mask == 2
    image[anterior_pixels] = np.clip(
        image[anterior_pixels].astype(np.int32) + np.array([20, 0, -10]), 0, 255
    ).astype(np.uint8)
    image[posterior_pixels] = np.clip(
        image[posterior_pixels].astype(np.int32) + np.array([-10, 0, 20]), 0, 255
    ).astype(np.uint8)

    # Add a small specular highlight blob (common in endoscopic images)
    hl_x = np.random.randint(center_x - radius // 2, center_x + radius // 2)
    hl_y = np.random.randint(center_y - radius // 2, center_y + radius // 2)
    cv2.circle(image, (hl_x, hl_y), max(2, radius // 8), (255, 255, 255), -1)

    # Slight Gaussian blur to soften edges like real optical images
    image = cv2.GaussianBlur(image, (3, 3), 0)

    return image, mask


def save_pair(image, mask, img_path, mask_path=None):
    cv2.imwrite(img_path, image)
    if mask_path is not None:
        cv2.imwrite(mask_path, mask)  # single channel PNG, values 0/1/2


def main():
    make_dirs()
    print("Generating synthetic dataset...")

    # --- Labeled set (50 images + masks) ---
    for i in range(NUM_LABELED):
        image, mask = generate_synthetic_pair()
        img_path = os.path.join(DATA_DIR, "labeled", "images", f"img_{i:04d}.png")
        mask_path = os.path.join(DATA_DIR, "labeled", "masks", f"img_{i:04d}.png")
        save_pair(image, mask, img_path, mask_path)

    # --- Unlabeled set (450 images only) ---
    for i in range(NUM_UNLABELED):
        image, _ = generate_synthetic_pair()
        img_path = os.path.join(DATA_DIR, "unlabeled", "images", f"img_{i:04d}.png")
        save_pair(image, None, img_path, None)

    # --- Test set (20 images + masks, held out for evaluation) ---
    for i in range(NUM_TEST):
        image, mask = generate_synthetic_pair()
        img_path = os.path.join(DATA_DIR, "test", "images", f"img_{i:04d}.png")
        mask_path = os.path.join(DATA_DIR, "test", "masks", f"img_{i:04d}.png")
        save_pair(image, mask, img_path, mask_path)

    print(
        f"Done. Created {NUM_LABELED} labeled, {NUM_UNLABELED} unlabeled, "
        f"{NUM_TEST} test image/mask pairs in '{DATA_DIR}/'."
    )


if __name__ == "__main__":
    main()
