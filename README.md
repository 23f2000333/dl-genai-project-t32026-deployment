# Steel Defect Detection — Streamlit

A minimal Streamlit interface for the DLGENAI4 steel-surface segmentation model.

## What the app does

1. Upload a steel image.
2. Run the five-model EfficientNet U-Net ensemble.
3. Apply the notebook's horizontal/vertical flip TTA and per-class thresholds.
4. Display the segmentation overlay and pixel counts.
5. Download the colored segmentation mask.

The model expects grayscale images and resizes them to **128 × 800**.

## 1. Prepare and upload the model files

Place the five original checkpoint ZIP files downloaded from Kaggle in this project folder, then run:

```bash
python prepare_weights.py
```

This creates the five `.pt` files in the format expected by the app. Upload those generated `.pt` files (not the original ZIP files) to a **public model repository** on https://huggingface.co/new

Upload these five `.pt` files to the repository root:

- `M4_pretrained_efficientnetb_best.pt`
- `M5_efficientnetb3_u_net_see_best.pt`
- `Q3_efficientnetb4_u_net_see_best.pt`
- `Q2_pretrained_efficientnetb_best.pt`
- `M6_efficientnetb4_u_net_see_best.pt`

The uploaded files must be the extracted `.pt` checkpoint files, not the outer ZIP files.

## 2. Push this project to GitHub

Keep `app.py`, `model.py`, `requirements.txt`, and `README.md` in the repository root.
Do not commit the large model checkpoints to ordinary Git.

## 3. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io/
2. Sign in with GitHub.
3. Choose the deployment repository and `app.py`.
4. In **Advanced settings → Secrets**, add:

```toml
HF_REPO_ID = "YOUR_HUGGINGFACE_USERNAME/steel-defect-models"
```

Replace the value with your actual Hugging Face model repository ID.

5. Deploy.

For a private Hugging Face model repository, also add `HF_TOKEN` to Streamlit Secrets and update the app to pass the token to `hf_hub_download`.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export HF_REPO_ID="YOUR_HUGGINGFACE_USERNAME/steel-defect-models"
streamlit run app.py
```

## Model details

The notebook selected five models and used `hv` test-time augmentation (no flip, horizontal flip, vertical flip, and both flips). The class thresholds and minimum-area filters in `model.py` are copied from the notebook's final inference settings.

Validation tuning score reported in the notebook: **0.7430** (held-out split-half tuning estimate: **0.7389**). These are validation metrics, not a guarantee of live deployment performance.
