import os
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from config import IMG_SIZE, FINAL_MODEL_PATH, STAGE1_MODEL_PATH, CLASS_NAMES
from utils import mask_to_rgb, overlay_mask, compute_metrics

st.set_page_config(page_title="Cervix Segmentation (U-Net)", layout="wide")
st.title("Cervix Ultrasound Image Segmentation")
st.caption("Lightweight U-Net + Semi-Supervised Pseudo-Labeling | Classes: Background, Anterior Lip (Green), Posterior Lip (Red)")


@st.cache_resource
def load_trained_model():
    path = FINAL_MODEL_PATH if os.path.exists(FINAL_MODEL_PATH) else STAGE1_MODEL_PATH
    if not os.path.exists(path):
        return None, None
    return tf.keras.models.load_model(path, compile=False), os.path.basename(path)


model, model_name = load_trained_model()

if model is None:
    st.error("No trained model found. Run `python train_pipeline.py` first.")
    st.stop()

st.sidebar.success(f"Loaded Model: `{model_name}`")
alpha = st.sidebar.slider("Overlay Opacity", 0.1, 0.9, 0.45, 0.05)

col_up1, col_up2 = st.columns(2)
with col_up1:
    img_file = st.file_uploader("Upload Cervix Ultrasound Image", type=["png", "jpg", "jpeg"])
with col_up2:
    mask_file = st.file_uploader("(Optional) Upload Ground Truth Mask for Evaluation", type=["png"])

if img_file is not None:
    pil_img = Image.open(img_file).convert("RGB")
    img_np = np.array(pil_img)
    img_resized = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img_norm = img_resized.astype(np.float32) / 255.0

    # Predict
    probs = model.predict(np.expand_dims(img_norm, axis=0), verbose=0)[0]
    pred_mask = np.argmax(probs, axis=-1).astype(np.uint8)
    mean_conf = float(np.mean(np.max(probs, axis=-1)))

    # Display results
    c1, c2, c3 = st.columns(3)
    c1.image(img_resized, caption="Input Ultrasound", use_container_width=True)
    c2.image(mask_to_rgb(pred_mask), caption="Predicted Mask (Green: Anterior, Red: Posterior)", use_container_width=True)
    c3.image(overlay_mask(img_norm, pred_mask, alpha=alpha), caption=f"Overlay (Avg Confidence: {mean_conf*100:.1f}%)", use_container_width=True)

    # Optional Ground Truth Comparison
    if mask_file is not None:
        gt_pil = Image.open(mask_file).convert("L")
        gt_resized = cv2.resize(np.array(gt_pil), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        pixel_acc, per_class_iou, mean_iou = compute_metrics(gt_resized, pred_mask)

        st.subheader("Validation Metrics vs. Ground Truth")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pixel Accuracy", f"{pixel_acc * 100:.2f}%")
        m2.metric("Mean IoU", f"{mean_iou * 100:.2f}%")
        m3.metric("Anterior Lip IoU", f"{per_class_iou['Anterior Lip'] * 100:.2f}%")
        m4.metric("Posterior Lip IoU", f"{per_class_iou['Posterior Lip'] * 100:.2f}%")