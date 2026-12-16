# Cervix Ultrasound Image Segmentation (Semi-Supervised U-Net)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://your-streamlit-app-link.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

A lightweight **U-Net** semantic segmentation system built in **TensorFlow/Keras** that segments cervical ultrasound scans into **Background**, **Anterior Lip**, and **Posterior Lip** regions. To overcome limited medical annotations, the project implements a **Semi-Supervised Learning (SSL)** pipeline using confidence-filtered **Pseudo-Labeling**, paired with an interactive **Streamlit** web application for live inference and evaluation.

---

## Live Demo
- **Web App:** [Click here to try the live Streamlit Demo](https://your-streamlit-app-link.streamlit.app) 

![Streamlit Demo Preview](assets/demo_screenshot.png)

---

## Dataset
This project uses the **FUGC 2025 Ultrasound Dataset (ISBI 2025)** from Kaggle.

| Split | Images | Annotations | Purpose |
| :--- | :---: | :---: | :--- |
| **Train (Labeled)** | 50 | Pixel-level masks | Stage 1 supervised training (augmented to 200) |
| **Train (Unlabeled)** | 450 | Unlabeled | Stage 2 pseudo-label generation |
| **Validation** | 90 | Pixel-level masks | Checkpointing, Early Stopping, LR Scheduling |
| **Test** | 300 | Pixel-level masks | Unbiased held-out evaluation |

**Segmentation Classes:**
- `0` — Background (Black)
- `1` — Anterior Lip (Green)
- `2` — Posterior Lip (Red)

---

## Key Features & Methodology
- **Lightweight U-Net Architecture:** Custom 3-level encoder-decoder U-Net (`16 → 32 → 64 → 128` filters) with `GroupNormalization`, `Dropout`, and L2 regularization to prevent overfitting in the low-label regime.
- **Class-Imbalance Handling:** Trained with a combined **Class-Weighted Cross-Entropy + Foreground-Focused Multi-Class Dice Loss** to prevent background collapse.
- **Confidence-Based Pseudo-Labeling:**
  1. **Stage 1:** Train U-Net on the 50 labeled images (augmented via flips and brightness/contrast jitter).
  2. **Stage 2:** Generate softmax predictions on the 450 unlabeled images, filtering out low-confidence scans and applying pixel-wise confidence weights (`sample_weight`).
  3. **Stage 3:** Retrain U-Net on the combined labeled + filtered pseudo-labeled dataset.
- **Automated Training & Evaluation:** Includes `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`, and evaluation via **Pixel Accuracy**, **Per-Class IoU**, and **Mean IoU (mIoU)** with automated mask visualizations.
- **Interactive Streamlit App:** Upload any cervical ultrasound image (and optional ground-truth mask) to inspect predicted masks, adjustable alpha overlays, confidence scores, and real-time IoU metrics.

---

## Sample Evaluation (Single Validation Scan)
- **Pixel Accuracy:** `76.96%`
- **Mean IoU (mIoU):** `51.07%`
- **Anterior Lip IoU:** `45.65%`
- **Posterior Lip IoU:** `33.54%`
- **Average Prediction Confidence:** `93.3%`

---

## Project Structure
```text
cervix_segmentation/
├── assets/
│   └── demo_screenshot.png
├── outputs/
│   ├── unet_final_semisupervised.keras
│   └── visualizations/
├── app.py                  # Streamlit web application
├── config.py               # Paths & hyperparameters
├── model.py                # Lightweight U-Net architecture
├── train_pipeline.py       # 3-stage Semi-Supervised training & evaluation
├── utils.py                # Data loading, IoU/Accuracy metrics, plotting
├── requirements.txt
└── README.md
```

---

## Quick Start (Run Locally)

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/jkaniish/YOUR-REPO-NAME.git](https://github.com/jkaniish/YOUR-REPO-NAME.git)
   cd YOUR-REPO-NAME
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit Web App (using the pre-trained model):**
   ```bash
   streamlit run app.py
   ```