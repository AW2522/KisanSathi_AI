"""
Crop-leaf disease inference for KisanSathi AI.

Loads the trained model(s) described by ``models/model_config.json`` and exposes:

* ``predict(image)``  -> a :class:`Prediction` with the top-k classes, the decision
  status (``ok`` / ``uncertain`` / ``not_leaf``) and the latency.
* ``gradcam(image)``  -> a heat-map overlay showing which pixels drove the decision.

The config either describes one EfficientNet-B0 (``ml/train.py``, E1-E5 format) or a list of
``members`` (``ml/evaluate_v2.py``): each member is a network with its own input size, and the
deployed prediction is the weighted average of the members' probabilities over the configured
test-time views (e.g. centre crop + its mirror image).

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
WEIGHTS_PATH = MODEL_DIR / "kisansathi_efficientnet_b0.pt"      # E1-E5 single-model format
CONFIG_PATH = MODEL_DIR / "model_config.json"
TIMM_NAMES = {"convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k"}


class ModelNotAvailableError(RuntimeError):
    """Raised when the trained model files are not present."""


class InvalidImageError(ValueError):
    """Raised when the input cannot be decoded as an image."""


@dataclass
class Prediction:
    label: str                       # top-1 class name (model label)
    confidence: float                # top-1 probability
    status: str                      # "ok" | "uncertain" | "not_leaf"
    top_k: list = field(default_factory=list)   # [(label, prob), ...]
    threshold: float = 0.5
    latency_s: float = 0.0


# ----------------------------------------------------------------------------
# Config & model loading
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise ModelNotAvailableError(f"Model config not found at {CONFIG_PATH}. Train the model with ml/train.py.")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def members(cfg: dict | None = None) -> list[dict]:
    """The networks to run. Old single-model configs are mapped onto the same structure."""
    cfg = cfg or load_config()
    if cfg.get("members"):
        return cfg["members"]
    return [{"arch": cfg.get("architecture", "efficientnet_b0"), "weights": WEIGHTS_PATH.name,
             "img_size": cfg["img_size"], "resize": cfg["resize"], "weight": 1.0}]


def views(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    if cfg.get("views"):
        return list(cfg["views"])
    return ["center", "center_flip"] if cfg.get("tta") else ["center"]


def build_network(arch: str, num_classes: int):
    import torch.nn as nn
    if arch == "efficientnet_b0":
        from torchvision import models
        net = models.efficientnet_b0(weights=None)
        net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.classifier[1].in_features, num_classes))
        return net
    if arch in TIMM_NAMES:
        import timm
        return timm.create_model(TIMM_NAMES[arch], pretrained=False, num_classes=num_classes)
    raise ValueError(f"Unknown architecture '{arch}'")


@lru_cache(maxsize=1)
def load_models() -> list:
    """[(member_config, network)] with trained weights loaded (cached for the process lifetime)."""
    import torch

    cfg = load_config()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    loaded = []
    for m in members(cfg):
        path = MODEL_DIR / m["weights"]
        if not path.exists():
            raise ModelNotAvailableError(f"Model weights not found at {path}. Train the model with ml/train.py.")
        net = build_network(m["arch"], cfg["num_classes"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict({k: v.float() for k, v in state.items()})    # weights may be stored as fp16
        loaded.append((m, net.eval()))
    return loaded


def load_model():
    """The main network (first member); kept for callers that warm up or inspect a single model."""
    return load_models()[0][1]


def is_model_available() -> bool:
    try:
        return CONFIG_PATH.exists() and all((MODEL_DIR / m["weights"]).exists() for m in members())
    except (OSError, ValueError, KeyError):
        return False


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


def view_tensor(img: Image.Image, view: str, size: int, resize: int):
    """Same views as ml/train_v2.py: 'center' = resize + centre crop, 'full' = whole image squashed; '_flip' mirrors."""
    from torchvision import transforms as T
    cfg = load_config()
    base = [T.Resize(resize), T.CenterCrop(size)] if view.startswith("center") else [T.Resize((size, size))]
    x = T.Compose(base + [T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])(img).unsqueeze(0)
    return x.flip(dims=[3]) if view.endswith("flip") else x


def _tensor(img: Image.Image):
    m = members()[0]
    return view_tensor(img, "center", m["img_size"], m["resize"])


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
def predict_proba(image_input) -> np.ndarray:
    """Probabilities over all classes: weighted average over ensemble members and test-time views."""
    import torch
    img = to_pil(image_input)
    total, weight_sum = None, 0.0
    with torch.inference_mode():
        for m, net in load_models():
            batch = torch.cat([view_tensor(img, v, m["img_size"], m["resize"]) for v in views()])
            prob = net(batch).softmax(1).mean(0)
            w = float(m.get("weight", 1.0))
            total = prob * w if total is None else total + prob * w
            weight_sum += w
    return (total / weight_sum).numpy()


def predict(image_input, k: int = 3) -> Prediction:
    import time
    cfg = load_config()
    load_models()  # one-time load is excluded from the reported inference latency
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
def _cam_layer(net):
    if hasattr(net, "features"):        # torchvision EfficientNet
        return net.features[-1]
    if hasattr(net, "stages"):          # timm ConvNeXt
        return net.stages[-1]
    raise ValueError("No Grad-CAM layer known for this network")


def gradcam(image_input, class_index: int | None = None, alpha: float = 0.45) -> Image.Image:
    """
    Gradient-weighted Class Activation Map on the last convolutional block of the main network.
    Returns the (resized, centre-cropped) input with a heat-map overlay.
    """
    import torch
    from matplotlib import colormaps

    m, net = load_models()[0]
    img = to_pil(image_input)
    x = view_tensor(img, "center", m["img_size"], m["resize"])
    store = {}

    def fwd_hook(_m, _i, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = _cam_layer(net).register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            logits = net(x)
            idx = int(logits.argmax(1)) if class_index is None else class_index
            net.zero_grad(set_to_none=True)
            logits[0, idx].backward()
    finally:
        handle.remove()

    act, grad = store["act"][0].detach(), store["grad"][0].detach()
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(0)).numpy()
    cam = cam / (cam.max() + 1e-8)

    size = m["img_size"]
    resized = img.resize(_resize_dims(img, m["resize"]), Image.BILINEAR)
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
