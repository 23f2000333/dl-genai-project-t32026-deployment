
import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from PIL import Image


# ============================================================
# IMAGE CONFIGURATION
# ============================================================

IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800

CHANNELS = 4

MEAN = 0.3510503
STD = 0.18351407


# ============================================================
# FIVE-MEMBER ENSEMBLE CONFIGURATION
# Order must match the MODEL_FILES list in app.py
# ============================================================

MODEL_CONFIGS = [
    {
        "encoder": "efficientnet-b4",
        "arch": "Unet",
        "file": "M4_pretrained_efficientnetb_best.pt",
    },
    {
        "encoder": "efficientnet-b3",
        "arch": "Unet",
        "file": "M5_efficientnetb3_u_net_see_best.pt",
    },
    {
        "encoder": "efficientnet-b4",
        "arch": "Unet",
        "file": "Q3_efficientnetb4_u_net_see_best.pt",
    },
    {
        "encoder": "efficientnet-b3",
        "arch": "UnetPlusPlus",
        "file": "Q2_pretrained_efficientnetb_best.pt",
    },
    {
        "encoder": "efficientnet-b4",
        "arch": "Unet",
        "file": "M6_efficientnetb4_u_net_see_best.pt",
    },
]


# ============================================================
# PER-CLASS POST-PROCESSING
# ============================================================

POSTPROCESS = [
    {"thr": 0.10, "min_area": 100, "gate": "none", "g": 0.0},
    {"thr": 0.15, "min_area": 200, "gate": "max", "g": 0.2},
    {"thr": 0.25, "min_area": 50, "gate": "max", "g": 0.3},
    {"thr": 0.25, "min_area": 0, "gate": "max", "g": 0.4},
]


# ============================================================
# TEST-TIME AUGMENTATION
# ============================================================

TTA_MODES = ["none", "h", "v", "hv"]


# ============================================================
# SEGMENTATION MODEL
# Supports both U-Net and U-Net++
# ============================================================

class SegmentationModel(nn.Module):

    def __init__(self, encoder, arch):
        super().__init__()

        if arch == "UnetPlusPlus":
            self.net = smp.UnetPlusPlus(
                encoder_name=encoder,
                encoder_weights=None,
                in_channels=1,
                classes=CHANNELS,
            )

        elif arch == "Unet":
            self.net = smp.Unet(
                encoder_name=encoder,
                encoder_weights=None,
                in_channels=1,
                classes=CHANNELS,
            )

        else:
            raise ValueError(
                f"Unsupported architecture: {arch}"
            )

    def forward(self, x):
        return self.net(x)


# ============================================================
# LOAD FIVE TRAINED CHECKPOINTS
# ============================================================

def load_ensemble(checkpoint_paths):

    if len(checkpoint_paths) != len(MODEL_CONFIGS):
        raise ValueError(
            f"Expected {len(MODEL_CONFIGS)} checkpoints, "
            f"but received {len(checkpoint_paths)}."
        )

    device = torch.device("cpu")
    models = []

    for path, config in zip(checkpoint_paths, MODEL_CONFIGS):

        print(f"Loading: {config['file']}")

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        model = SegmentationModel(
            encoder=config["encoder"],
            arch=config["arch"],
        )

        model.load_state_dict(checkpoint["model"])

        model.eval()
        model.to(device)

        models.append(model)

        print(
            f"Successfully loaded {config['file']} "
            f"({config['arch']} + {config['encoder']})"
        )

    return models


# ============================================================
# TEST-TIME AUGMENTATION PREDICTION
# ============================================================

def _tta_probability(model, x):

    predictions = []

    for mode in TTA_MODES:

        # Apply transformation
        if mode == "none":
            transformed = x

        elif mode == "h":
            transformed = torch.flip(x, dims=[3])

        elif mode == "v":
            transformed = torch.flip(x, dims=[2])

        else:
            transformed = torch.flip(x, dims=[2, 3])

        # Model prediction
        logits = model(
            (transformed - MEAN) / STD
        )

        probability = torch.sigmoid(logits)

        # Reverse transformation
        if mode == "h":
            probability = torch.flip(
                probability, dims=[3]
            )

        elif mode == "v":
            probability = torch.flip(
                probability, dims=[2]
            )

        elif mode == "hv":
            probability = torch.flip(
                probability, dims=[2, 3]
            )

        predictions.append(probability)

    # Average the four TTA predictions
    return torch.stack(predictions).mean(dim=0)


# ============================================================
# FINAL ENSEMBLE PREDICTION
# ============================================================

@torch.inference_mode()
def predict(models, image):

    if len(models) != len(MODEL_CONFIGS):
        raise ValueError(
            f"Expected {len(MODEL_CONFIGS)} models, "
            f"but received {len(models)}."
        )

    # Resize input image
    image = image.resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        Image.Resampling.BILINEAR,
    )

    # Convert to grayscale and normalize
    array = np.asarray(
        image.convert("L"),
        dtype=np.float32,
    ) / 255.0

    # Convert to PyTorch tensor: (1, 1, H, W)
    x = torch.from_numpy(array).unsqueeze(0).unsqueeze(0)

    # Get TTA predictions from all five models
    model_probabilities = [
        _tta_probability(model, x)
        for model in models
    ]

    # Average predictions across the five models
    probabilities = torch.stack(
        model_probabilities
    ).mean(dim=0)[0]

    # ========================================================
    # PER-CLASS THRESHOLD AND POST-PROCESSING
    # ========================================================

    masks = torch.zeros_like(
        probabilities,
        dtype=torch.bool,
    )

    for class_index, params in enumerate(POSTPROCESS):

        class_probability = probabilities[class_index]

        # Apply class-specific threshold
        class_mask = (
            class_probability >= params["thr"]
        )

        # Minimum area condition
        keep = (
            int(class_mask.sum())
            >= max(params["min_area"], 1)
        )

        # Maximum probability gate
        if params["gate"] == "max":

            keep = (
                keep
                and float(class_probability.max()) >= params["g"]
            )

        if keep:
            masks[class_index] = class_mask

    return masks.numpy(), probabilities.numpy()
