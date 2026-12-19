"""Reusable inference for the plant-disease checkpoints (independent of the training notebook).

    from plant_inference import PlantDiseaseClassifier
    clf = PlantDiseaseClassifier("outputs/efficientnet_b0/best.pt")
    probs = clf.predict_proba(image)      # {"bacterial": 0.01, "fungal": 0.02, ...} (sums to 1)

`image` may be a PIL image, a file path, raw bytes, or a file-like object (e.g. Streamlit's UploadedFile).
"""
import io
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T
from torchvision.transforms import InterpolationMode

_BUILDERS = {
    "efficientnet_b0": models.efficientnet_b0,
    "mobilenet_v3_large": models.mobilenet_v3_large,
    "resnet50": models.resnet50,
}


def _build_architecture(model_key, num_classes):
    model = _BUILDERS[model_key](weights=None)        # no download: the trained weights come from the checkpoint
    if model_key == "efficientnet_b0":
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_key == "mobilenet_v3_large":
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    else:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _eval_transform(p):
    """Same ops as the notebook's evaluation transform, rebuilt from the parameters stored in the checkpoint."""
    return T.Compose([
        T.Resize(p["resize_size"], interpolation=InterpolationMode(p["interpolation"]), antialias=True),
        T.CenterCrop(p["crop_size"]),
        T.ToTensor(),
        T.Normalize(p["mean"], p["std"]),
    ])


def _to_rgb_pil(image):
    if isinstance(image, Image.Image):
        img = image
    elif isinstance(image, (str, Path)):
        img = Image.open(image)
    elif isinstance(image, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image))
    else:                                              # file-like object, e.g. st.file_uploader result
        if hasattr(image, "seek"):
            image.seek(0)
        img = Image.open(image)
    return img.convert("RGB")


class PlantDiseaseClassifier:
    def __init__(self, checkpoint_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.class_names = list(ckpt["class_names"])
        self.model_key = ckpt["model_key"]
        self.display_name = ckpt.get("display_name", self.model_key)
        model = _build_architecture(self.model_key, len(self.class_names))
        model.load_state_dict(ckpt["state_dict"])
        self.model = model.to(self.device).eval()
        self.transform = _eval_transform(ckpt["preprocess"])
        self.info = {k: ckpt.get(k) for k in ("model_key", "display_name", "pretrained_weights", "epoch", "val_macro_f1", "seed")}

    @torch.no_grad()
    def predict_proba(self, image):
        """Return {class_name: probability} for one image (softmax over the five trained classes)."""
        x = self.transform(_to_rgb_pil(image)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x).float(), dim=1)[0].cpu().tolist()
        return dict(zip(self.class_names, probs))

    def predict(self, image):
        """Return (top_class, its_probability, full_probability_dict)."""
        probs = self.predict_proba(image)
        top = max(probs, key=probs.get)
        return top, probs[top], probs
