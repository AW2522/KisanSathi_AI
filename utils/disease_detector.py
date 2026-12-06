"""
Crop-leaf disease inference for KisanSathi AI.

Loads the EfficientNet-B0 model trained by ``ml/train.py`` (weights in ``models/``)
and exposes:

* ``predict(image)``  -> a :class:`Prediction` with the top-k classes, the decision
  status (``ok`` / ``uncertain`` / ``not_leaf``) and the raw probabilities.
* ``gradcam(image)``  -> a heat-map overlay showing which pixels drove the decision.

There are deliberately **no hard-coded fallback answers**: if the model is missing
or the input is not a usable image, an exception is raised and the UI reports it.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
WEIGHTS_PATH = MODEL_DIR / "kisansathi_efficientnet_b0.pt"
CONFIG_PATH = MODEL_DIR / "model_config.json"


class ModelNotAvailableError(RuntimeError):
    """Raised when the trained model files are not present."""


class InvalidImageError(ValueError):
    """Raised when the input cannot be decoded as an image."""


@dataclass
class Prediction:
    label: str                       # top-1 class name (model label)
    confidence: float                # top-1 softmax probability
    status: str                      # "ok" | "uncertain" | "not_leaf"
    top_k: list = field(default_factory=list)   # [(label, prob), ...]
    threshold: float = 0.5
    latency_s: float = 0.0


# ----------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise ModelNotAvailableError(f"Model config not found at {CONFIG_PATH}. Train the model with ml/train.py.")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_model():
    """Builds the network and loads trained weights (cached for the process lifetime)."""
    import torch
    import torch.nn as nn
    from torchvision import models

    if not WEIGHTS_PATH.exists():
        raise ModelNotAvailableError(f"Model weights not found at {WEIGHTS_PATH}. Train the model with ml/train.py.")
    cfg = load_config()
    model = models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, cfg["num_classes"]))
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    return model


def is_model_available() -> bool:
    return WEIGHTS_PATH.exists() and CONFIG_PATH.exists()


# ----------------------------------------------------------------------------
# Pre-processing
# ----------------------------------------------------------------------------
def to_pil(image_input) -> Image.Image:
    """Accepts a PIL image, bytes, a file-like object (Streamlit upload/camera) or a path."""
    try:
        if isinstance(image_input, Image.Image):
            img = image_input
        elif isinstance(image_input, (bytes, bytearray)):
            img = Image.open(io.BytesIO(image_input))
        elif hasattr(image_input, "getvalue"):
            img = Image.open(io.BytesIO(image_input.getvalue()))
        elif hasattr(image_input, "read"):
            data = image_input.read()
            if hasattr(image_input, "seek"):
                image_input.seek(0)
            img = Image.open(io.BytesIO(data))
        else:
            img = Image.open(str(image_input))
        img = ImageOps.exif_transpose(img)  # phone photos carry their rotation in EXIF
        return img.convert("RGB")
    except Exception as exc:  # PIL raises several different exception types
        raise InvalidImageError(f"Could not read the image: {exc}") from exc


def _transform():
    from torchvision import transforms as T
    cfg = load_config()
    return T.Compose([T.Resize(cfg["resize"]), T.CenterCrop(cfg["img_size"]),
                      T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])


def _tensor(img: Image.Image):
    return _transform()(img).unsqueeze(0)


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
def predict_proba(image_input) -> np.ndarray:
    """Softmax probabilities over all classes (with flip-TTA if the model was deployed with it)."""
    import torch
    cfg, model = load_config(), load_model()
    x = _tensor(to_pil(image_input))
    with torch.inference_mode():
        prob = model(x).softmax(1)
        if cfg.get("tta"):
            prob = 0.5 * (prob + model(torch.flip(x, dims=[3])).softmax(1))
    return prob[0].numpy()


def predict(image_input, k: int = 3) -> Prediction:
    import time
    cfg = load_config()
    load_model()  # one-time load is excluded from the reported inference latency
    t0 = time.perf_counter()
    probs = predict_proba(image_input)
    latency = time.perf_counter() - t0
    names = cfg["class_names"]
    order = np.argsort(-probs)[:k]
    top = [(names[i], float(probs[i])) for i in order]
    label, conf = top[0]
    threshold = float(cfg.get("confidence_threshold", 0.5))
    if label == cfg.get("not_a_leaf_label", "Not_a_leaf"):
        status = "not_leaf"
    elif conf < threshold:
        status = "uncertain"
    else:
        status = "ok"
    return Prediction(label=label, confidence=conf, status=status, top_k=top, threshold=threshold, latency_s=latency)


# ----------------------------------------------------------------------------
# Explainability: Grad-CAM
# ----------------------------------------------------------------------------
def gradcam(image_input, class_index: int | None = None, alpha: float = 0.45) -> Image.Image:
    """
    Gradient-weighted Class Activation Map on the last convolutional block.
    Returns the (resized, centre-cropped) input with a heat-map overlay.
    """
    import torch
    from matplotlib import colormaps

    cfg, model = load_config(), load_model()
    img = to_pil(image_input)
    x = _tensor(img).requires_grad_(False)
    target_layer = model.features[-1]
    store = {}

    def fwd_hook(_m, _i, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            logits = model(x)
            idx = int(logits.argmax(1)) if class_index is None else class_index
            model.zero_grad(set_to_none=True)
            logits[0, idx].backward()
    finally:
        handle.remove()

    act, grad = store["act"][0].detach(), store["grad"][0].detach()
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(0)).numpy()
    cam = cam / (cam.max() + 1e-8)

    size = cfg["img_size"]
    resized = img.resize(_resize_dims(img, cfg["resize"]), Image.BILINEAR)
    left, top = (resized.width - size) // 2, (resized.height - size) // 2
    base = resized.crop((left, top, left + size, top + size))  # same view the model saw
    heat = Image.fromarray(np.uint8(cam * 255)).resize((size, size), Image.BILINEAR)
    colored = colormaps["inferno"](np.asarray(heat) / 255.0)[..., :3]
    overlay = (1 - alpha) * np.asarray(base, dtype=np.float32) / 255.0 + alpha * colored
    return Image.fromarray(np.uint8(np.clip(overlay, 0, 1) * 255))


def _resize_dims(img: Image.Image, short_side: int):
    w, h = img.size
    scale = short_side / min(w, h)
    return max(1, round(w * scale)), max(1, round(h * scale))
