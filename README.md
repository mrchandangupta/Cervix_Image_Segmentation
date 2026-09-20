# Cervix Image Segmentation using U-Net (Semi-Supervised, Pseudo-Labeling)

A lightweight, end-to-end pipeline that segments cervix images into three
classes — **Background (0)**, **Anterior Lip (1)**, **Posterior Lip (2)** —
using a compact U-Net and a semi-supervised **pseudo-labeling** strategy.

## Why pseudo-labeling?

Only 50 of the 500 images are assumed to have ground-truth masks (as is
common in medical imaging, where labeling is expensive). The pipeline:

1. Trains a U-Net on the 50 labeled images.
2. Uses that model to predict masks for the 450 unlabeled images
   (accepting only confident predictions as "pseudo-labels").
3. Retrains a fresh U-Net on the full combined dataset
   (50 true + accepted pseudo-labeled images) for a final, more robust model.

## Project structure

```
generate_dummy_data.py   # Creates a synthetic dataset (run this first)
model.py                 # U-Net architecture (tf.keras, standard layers only)
dataset.py                # Data loading / preprocessing utilities
train.py                  # 3-step semi-supervised training pipeline
evaluate.py                # Metrics + visualization on the test set
requirements.txt
```

Generated at runtime:

```
data/
    labeled/images/    labeled/masks/     (50 pairs)
    unlabeled/images/                     (450 images)
    pseudo/images/     pseudo/masks/      (filled in by train.py, Step 2)
    test/images/       test/masks/        (20 pairs, held out)
models/
    unet_stage1.h5           # trained on 50 labeled images
    unet_stage2_final.h5     # trained on combined true+pseudo dataset
outputs/
    stage1_training_history.csv
    stage2_training_history.csv
    test_metrics.csv
    evaluation_results.png
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# 1. Generate the synthetic dummy dataset (128x128, 3 classes)
python generate_dummy_data.py

# 2. Run the full semi-supervised training pipeline
#    (Step 1: train on labeled -> Step 2: pseudo-label -> Step 3: retrain)
python train.py

# 3. Evaluate the final model on the held-out test set
python evaluate.py
```

## Notes

- The synthetic dataset in `generate_dummy_data.py` mimics the target
  structure (a cervix disk split into anterior/posterior halves) purely so
  the pipeline is runnable out-of-the-box. Swap in real labeled/unlabeled
  images (matching filenames between `images/` and `masks/` folders) to use
  real data — no other code changes are required.
- Pseudo-labels are only accepted if the model's average softmax confidence
  on that image is at or above `PSEUDO_CONFIDENCE_THRESHOLD` (default 0.60)
  in `train.py`, to avoid reinforcing low-quality predictions.
- The U-Net (`model.py`) uses a small base filter count (16) to stay
  lightweight and train quickly on CPU; increase `base_filters` in
  `build_unet()` for higher capacity on larger/real datasets.
