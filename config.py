import os

# Image & Model settings
IMG_SIZE = 256          # 256x256 keeps U-Net fast and lightweight
NUM_CLASSES = 3         # 0: Background, 1: Anterior Lip, 2: Posterior Lip
BATCH_SIZE = 8
EPOCHS_STAGE1 = 30      # Supervised training on 50 labeled images
EPOCHS_STAGE2 = 40      # Semi-supervised retraining on combined dataset
LEARNING_RATE = 1e-3

# Pseudo-labeling settings
CONF_THRESHOLD = 0.75   # Softmax probability threshold for confident pixels
MIN_CONF_RATIO = 0.60   # Minimum % of confident pixels required to keep an unlabeled image

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

TRAIN_LABELED_IMG = os.path.join(DATA_DIR, "train_labeled", "images")
TRAIN_LABELED_MASK = os.path.join(DATA_DIR, "train_labeled", "masks")
TRAIN_UNLABELED_IMG = os.path.join(DATA_DIR, "train_unlabeled", "images")
VAL_IMG = os.path.join(DATA_DIR, "val", "images")
VAL_MASK = os.path.join(DATA_DIR, "val", "masks")
TEST_IMG = os.path.join(DATA_DIR, "test", "images")
TEST_MASK = os.path.join(DATA_DIR, "test", "masks")

PSEUDO_MASK_DIR = os.path.join(OUTPUT_DIR, "pseudo_masks")
STAGE1_MODEL_PATH = os.path.join(OUTPUT_DIR, "unet_stage1_supervised.keras")
FINAL_MODEL_PATH = os.path.join(OUTPUT_DIR, "unet_final_semisupervised.keras")
VIS_DIR = os.path.join(OUTPUT_DIR, "visualizations")

# Class Names & RGB Colors for visualization
CLASS_NAMES = ["Background", "Anterior Lip", "Posterior Lip"]
CLASS_COLORS = {
    0: (0, 0, 0),       # Black  - Background
    1: (0, 255, 0),     # Green  - Anterior Lip
    2: (255, 0, 0),     # Red    - Posterior Lip
}