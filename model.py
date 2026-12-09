import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from PIL import Image

IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800
CHANNELS = 4
MEAN = 0.3510503
STD = 0.18351407

MODEL_CONFIGS = [
    {"encoder": "efficientnet-b4", "file": "M4_pretrained_efficientnetb_best.pt"},
    {"encoder": "efficientnet-b3", "file": "M5_efficientnetb3_u_net_see_best.pt"},
    {"encoder": "efficientnet-b4", "file": "Q3_efficientnetb4_u_net_see_best.pt"},
    {"encoder": "efficientnet-b3", "file": "Q2_pretrained_efficientnetb_best.pt"},
    {"encoder": "efficientnet-b4", "file": "M6_efficientnetb4_u_net_see_best.pt"},
]

POSTPROCESS = [
    {"thr": 0.10, "min_area": 100, "gate": "none", "g": 0.0},
    {"thr": 0.15, "min_area": 200, "gate": "max", "g": 0.2},
    {"thr": 0.25, "min_area": 50, "gate": "max", "g": 0.3},
    {"thr": 0.25, "min_area": 0, "gate": "max", "g": 0.4},
]

TTA_MODES = ["none", "h", "v", "hv"]


class SegmentationModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.net = smp.UnetPlusPlus(
            encoder_name=encoder,
            encoder_weights=None,
            in_channels=1,
            classes=CHANNELS,
        )

    def forward(self, x):
        return self.net(x)


def load_ensemble(checkpoint_paths):
    device = torch.device("cpu")
    models = []

    for path, config in zip(checkpoint_paths, MODEL_CONFIGS):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = SegmentationModel(config["encoder"])
        model.load_state_dict(checkpoint["model"])
        model.eval()
        models.append(model.to(device))

    return models


def _tta_probability(model, x):
    predictions = []

    for mode in TTA_MODES:
        if mode == "none":
            transformed = x
        elif mode == "h":
            transformed = torch.flip(x, dims=[3])
        elif mode == "v":
            transformed = torch.flip(x, dims=[2])
        else:
            transformed = torch.flip(x, dims=[2, 3])

        logits = model((transformed - MEAN) / STD)
        probability = torch.sigmoid(logits)

        if mode == "h":
            probability = torch.flip(probability, dims=[3])
        elif mode == "v":
            probability = torch.flip(probability, dims=[2])
        elif mode == "hv":
            probability = torch.flip(probability, dims=[2, 3])

        predictions.append(probability)

    return torch.stack(predictions).mean(dim=0)


@torch.inference_mode()
def predict(models, image):
    image = image.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.Resampling.BILINEAR)
    array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    x = torch.from_numpy(array).unsqueeze(0).unsqueeze(0)

    model_probabilities = [_tta_probability(model, x) for model in models]
    probabilities = torch.stack(model_probabilities).mean(dim=0)[0]

    masks = torch.zeros_like(probabilities, dtype=torch.bool)

    for class_index, params in enumerate(POSTPROCESS):
        class_probability = probabilities[class_index]
        class_mask = class_probability >= params["thr"]
        keep = int(class_mask.sum()) >= max(params["min_area"], 1)

        if params["gate"] == "max":
            keep = keep and float(class_probability.max()) >= params["g"]

        if keep:
            masks[class_index] = class_mask

    return masks.numpy(), probabilities.numpy()
