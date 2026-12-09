import io
import os

import numpy as np
import streamlit as st
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from model import load_ensemble, predict

st.set_page_config(page_title="Steel Defect Detection", page_icon="🔍", layout="centered")

st.title("Steel Defect Detection")
st.write("Upload a steel surface image to detect and segment defects.")

HF_REPO_ID = st.secrets.get(
    "HF_REPO_ID",
    "Mrinal2/steel-defect-models2"
)

MODEL_FILES = [
    "M4_pretrained_efficientnetb_best.pt",
    "M5_efficientnetb3_u_net_see_best.pt",
    "Q3_efficientnetb4_u_net_see_best.pt",
    "Q2_pretrained_efficientnetb_best.pt",
    "M6_efficientnetb4_u_net_see_best.pt",
]

@st.cache_resource(show_spinner="Loading trained models. This may take a minute...")
def get_models():
    paths = [
        hf_hub_download(repo_id=HF_REPO_ID, filename=name, token=os.getenv("HF_TOKEN"))
        for name in MODEL_FILES
    ]
    return load_ensemble(paths)

uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("L")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Predict defects", type="primary", use_container_width=True):
        if HF_REPO_ID.startswith("YOUR_USERNAME"):
            st.error("Set HF_REPO_ID in your Streamlit Secrets before running predictions.")
            st.stop()

        models = get_models()
        with st.spinner("Running defect segmentation..."):
            masks, probabilities = predict(models, image)

        names = ["defect_a", "defect_b", "defect_c", "defect_d"]
        colors = [
            (230, 159, 0),
            (86, 180, 233),
            (0, 158, 115),
            (204, 121, 167),
        ]

        original = np.asarray(image.resize((800, 128)))
        overlay = np.stack([original] * 3, axis=-1).astype(np.uint8)
        color_mask = np.zeros((128, 800, 3), dtype=np.uint8)

        st.subheader("Prediction results")
        found = []
        for index, name in enumerate(names):
            count = int(masks[index].sum())
            if count:
                found.append(name)
                color_mask[masks[index]] = colors[index]

        overlay = (0.55 * overlay + 0.45 * color_mask).clip(0, 255).astype(np.uint8)
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original", use_container_width=True)
        with col2:
            st.image(overlay, caption="Predicted segmentation", use_container_width=True)

        if found:
            st.success("Detected: " + ", ".join(found))
        else:
            st.info("No defects detected.")

        st.write("**Defect pixel counts**")
        for index, name in enumerate(names):
            st.write(f"- {name}: {int(masks[index].sum()):,} pixels")

        mask_image = Image.fromarray(color_mask)
        buffer = io.BytesIO()
        mask_image.save(buffer, format="PNG")
        st.download_button(
            "Download segmentation mask",
            data=buffer.getvalue(),
            file_name="predicted_mask.png",
            mime="image/png",
            use_container_width=True,
        )
