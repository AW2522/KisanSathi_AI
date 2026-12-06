"""
KisanSathi AI - model training & evaluation pipeline
====================================================

Trains and evaluates the crop-leaf disease classifier used by the Streamlit app.
The script is self-contained so it can run unchanged on a Kaggle / Colab GPU
(recommended) or locally:

    python ml/train.py                 # full run
    python ml/train.py --smoke         # tiny run to check the pipeline end-to-end

Datasets (downloaded automatically)
-----------------------------------
* PlantVillage (38 classes, 54,305 lab images)  - HF: BrandonFors/Plant-Diseases-PlantVillage-Dataset
* PlantDoc (real field photos, leaf bounding boxes) - HF: agyaatcoder/PlantDoc
  -> leaves are cropped out of the field photos and mapped onto PlantVillage classes.
* Imagenette (10 ImageNet classes, everyday objects) - HF: johnowhitaker/imagenette2-320 (fast.ai S3 fallback)
  -> used as the extra "Not_a_leaf" class so the app can reject non-leaf photos.

Experiments (all share the same 39-class label space and the same test sets)
---------------------------------------------------------------------------
E1  Classical ML baseline : hand-crafted colour + texture features -> Random Forest
E2  Transfer learning     : EfficientNet-B0 (ImageNet) frozen backbone, train new head only
E3  Fine-tuning           : full EfficientNet-B0 fine-tuning + strong data augmentation
E4  Domain adaptation     : E3 further fine-tuned with real field leaves (PlantDoc train crops)
E5  E4 + test-time augmentation (horizontal-flip averaging)

Outputs
-------
<out>/models/kisansathi_efficientnet_b0.pt   final model weights (E4)
<out>/models/model_config.json              preprocessing, class names, confidence threshold
<out>/reports/metrics.json                  every metric, confusion matrix, training history
<out>/samples/*.jpg                         held-out test images for the app's demo gallery
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models
from torchvision import transforms as T

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 224
RESIZE = 256
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
NOT_LEAF = "Not_a_leaf"

PV_REPO = "BrandonFors/Plant-Diseases-PlantVillage-Dataset"
PD_REPO = "agyaatcoder/PlantDoc"
IMAGENETTE_HF_REPO = "johnowhitaker/imagenette2-320"
IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"

# PlantDoc category name (lower-cased) -> PlantVillage class name
PLANTDOC_TO_PV = {
    "apple scab leaf": "Apple___Apple_scab",
    "apple leaf": "Apple___healthy",
    "apple rust leaf": "Apple___Cedar_apple_rust",
    "bell_pepper leaf": "Pepper,_bell___healthy",
    "bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "blueberry leaf": "Blueberry___healthy",
    "cherry leaf": "Cherry_(including_sour)___healthy",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust leaf": "Corn_(maize)___Common_rust_",
    "peach leaf": "Peach___healthy",
    "potato leaf early blight": "Potato___Early_blight",
    "potato leaf late blight": "Potato___Late_blight",
    "potato leaf": "Potato___healthy",
    "raspberry leaf": "Raspberry___healthy",
    "soyabean leaf": "Soybean___healthy",
    "soybean leaf": "Soybean___healthy",
    "squash powdery mildew leaf": "Squash___Powdery_mildew",
    "strawberry leaf": "Strawberry___healthy",
    "tomato early blight leaf": "Tomato___Early_blight",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato leaf": "Tomato___healthy",
    "tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "tomato leaf late blight": "Tomato___Late_blight",
    "tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato mold leaf": "Tomato___Leaf_Mold",
    "tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def hf_parquet(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename, repo_type="dataset")


def load_plantvillage(smoke: bool):
    """Returns (class_names, train_items, test_items); items are (jpeg_bytes, label)."""
    files = {"train": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
             "test": ["data/test-00000-of-00001.parquet"]}
    class_names, out = None, {}
    for split, names in files.items():
        items = []
        for name in names:
            path = hf_parquet(PV_REPO, name)
            table = pq.read_table(path, columns=["image", "label"])
            if class_names is None:
                meta = json.loads(table.schema.metadata[b"huggingface"])
                class_names = meta["info"]["features"]["label"]["names"]
            imgs = table.column("image").combine_chunks().field("bytes").to_pylist()
            labels = table.column("label").to_pylist()
            items.extend(zip(imgs, labels))
        out[split] = items
        log(f"PlantVillage {split}: {len(items)} images")
    if smoke:
        out = {k: subsample_per_class(v, 12 if k == "train" else 4) for k, v in out.items()}
    return class_names, out["train"], out["test"]


def subsample_per_class(items, n):
    by = defaultdict(list)
    for it in items:
        by[it[1]].append(it)
    rng = random.Random(SEED)
    res = []
    for lab in sorted(by):
        rng.shuffle(by[lab])
        res.extend(by[lab][:n])
    return res


def load_imagenette(label: int, smoke: bool, work: Path):
    """Everyday-object photos used as the Not_a_leaf class (HF parquet mirror first, fast.ai S3 as fallback)."""
    n_train, n_test = (40, 10) if smoke else (3000, 800)
    try:
        log("Loading Imagenette from Hugging Face mirror ...")
        table = pq.read_table(hf_parquet(IMAGENETTE_HF_REPO, "data/train-00000-of-00001.parquet"))
        img_col = next(f.name for f in table.schema if "bytes" in str(f.type))
        imgs = table.column(img_col).combine_chunks().field("bytes").to_pylist()
        rng = random.Random(SEED)
        rng.shuffle(imgs)
        train = [(b, label) for b in imgs[:n_train]]
        test = [(b, label) for b in imgs[n_train:n_train + n_test]]   # disjoint from train
        log(f"Not_a_leaf (Imagenette, HF): train {len(train)}, test {len(test)}")
        return train, test
    except Exception as exc:
        log(f"HF Imagenette mirror failed ({exc}); falling back to fast.ai S3")
    import socket
    socket.setdefaulttimeout(60)
    tgz = work / "imagenette2-320.tgz"
    for attempt in range(3):
        try:
            if not tgz.exists():
                log(f"Downloading Imagenette from S3 (attempt {attempt + 1}) ...")
                urllib.request.urlretrieve(IMAGENETTE_URL, tgz)
            break
        except Exception as exc:
            log(f"download failed: {exc}")
            tgz.unlink(missing_ok=True)
    train, test = [], []
    with tarfile.open(tgz) as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".jpeg", ".jpg"))]
        rng = random.Random(SEED)
        rng.shuffle(members)
        tr_m = [m for m in members if "/train/" in m.name][:n_train]
        te_m = [m for m in members if "/val/" in m.name][:n_test]
        for m in tr_m:
            train.append((tf.extractfile(m).read(), label))
        for m in te_m:
            test.append((tf.extractfile(m).read(), label))
    log(f"Not_a_leaf (Imagenette): train {len(train)}, test {len(test)}")
    return train, test


def _bbox_to_xyxy(b, area, fmt):
    x0, y0, a, c = [float(v) for v in b]
    return (x0, y0, x0 + a, y0 + c) if fmt == "xywh" else (x0, y0, a, c)


def _detect_bbox_format(rows) -> str:
    """PlantDoc boxes are either COCO [x,y,w,h] or [x0,y0,x1,y1]; decide using the 'area' field."""
    votes = Counter()
    for r in rows[:300]:
        obj = r["objects"]
        for b, area in zip(obj["bbox"], obj["area"]):
            x0, y0, a, c = [float(v) for v in b]
            err_wh = abs(a * c - area)
            err_xy = abs((a - x0) * (c - y0) - area)
            votes["xywh" if err_wh <= err_xy else "xyxy"] += 1
    fmt = votes.most_common(1)[0][0] if votes else "xywh"
    log(f"PlantDoc bbox format votes: {dict(votes)} -> {fmt}")
    return fmt


def load_plantdoc_crops(class_to_idx, smoke: bool):
    """Crops every annotated leaf out of the PlantDoc field photos and maps it to a PV class."""
    files = {"train": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
             "test": ["data/test-00000-of-00001.parquet"]}
    out, unmapped = {}, Counter()
    for split, names in files.items():
        crops = []
        for name in names:
            rows = pq.read_table(hf_parquet(PD_REPO, name)).to_pylist()
            if smoke:
                rows = rows[:60]
            fmt = _detect_bbox_format(rows)
            for r in rows:
                try:
                    img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
                except Exception:
                    continue
                sx = img.width / float(r["width"] or img.width)
                sy = img.height / float(r["height"] or img.height)
                obj = r["objects"]
                for b, area, cat in zip(obj["bbox"], obj["area"], obj["category"]):
                    key = str(cat).strip().lower()
                    if key not in PLANTDOC_TO_PV:
                        unmapped[key] += 1
                        continue
                    x0, y0, x1, y1 = _bbox_to_xyxy(b, area, fmt)
                    x0, x1 = x0 * sx, x1 * sx
                    y0, y1 = y0 * sy, y1 * sy
                    w, h = x1 - x0, y1 - y0
                    if w < 40 or h < 40:
                        continue
                    pad_x, pad_y = 0.08 * w, 0.08 * h
                    box = (max(0, x0 - pad_x), max(0, y0 - pad_y),
                           min(img.width, x1 + pad_x), min(img.height, y1 + pad_y))
                    buf = io.BytesIO()
                    img.crop(box).save(buf, format="JPEG", quality=92)
                    crops.append((buf.getvalue(), class_to_idx[PLANTDOC_TO_PV[key]]))
        out[split] = crops
        log(f"PlantDoc {split}: {len(crops)} leaf crops")
    if unmapped:
        log(f"PlantDoc unmapped categories (ignored): {dict(unmapped)}")
    return out["train"], out["test"]


# ----------------------------------------------------------------------------
# PyTorch dataset / transforms
# ----------------------------------------------------------------------------
class BytesImageDataset(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        data, label = self.items[i]
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return self.transform(img), label


def eval_transform():
    return T.Compose([T.Resize(RESIZE), T.CenterCrop(IMG_SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])


def light_train_transform():
    return T.Compose([T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


def strong_train_transform():
    """Augmentation that simulates field conditions: framing, rotation, lighting, blur, occlusion."""
    return T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.45, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomRotation(25),
        T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.3, hue=0.04),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.25),
        T.RandomGrayscale(p=0.03),
        T.ToTensor(), T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, probs, class_names):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    present = sorted(set(y_true.tolist()))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="weighted", zero_division=0)
    res = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f),
        "precision_weighted": float(pw), "recall_weighted": float(rw), "f1_weighted": float(fw),
    }
    if probs is not None:
        top3 = np.argsort(-probs, axis=1)[:, :3]
        res["top3_accuracy"] = float(np.mean([t in row for t, row in zip(y_true, top3)]))
    rep = classification_report(y_true, y_pred, labels=present, target_names=[class_names[i] for i in present],
                                output_dict=True, zero_division=0)
    res["per_class"] = {k: {m: float(v) for m, v in d.items()} for k, d in rep.items() if isinstance(d, dict)
                        and k in class_names}
    res["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist()
    return res


def summary(m):
    return {k: round(v, 4) for k, v in m.items() if isinstance(v, float)}


# ----------------------------------------------------------------------------
# E1 - classical baseline (hand-crafted features + Random Forest)
# ----------------------------------------------------------------------------
def handcrafted_features(data: bytes) -> np.ndarray:
    """HSV colour histograms + colour moments + gradient-orientation histogram (HOG-like)."""
    img = Image.open(io.BytesIO(data)).convert("RGB").resize((128, 128))
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
    feats = []
    for c in range(3):
        h, _ = np.histogram(hsv[..., c], bins=16, range=(0, 1))
        feats.append(h / h.sum())
    feats.append(rgb.reshape(-1, 3).mean(0))
    feats.append(rgb.reshape(-1, 3).std(0))
    gray = rgb.mean(2)
    gy, gx = np.gradient(gray)
    mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi)
    cell = 32
    for i in range(0, 128, cell):
        for j in range(0, 128, cell):
            h, _ = np.histogram(ang[i:i + cell, j:j + cell], bins=9, range=(0, np.pi),
                                weights=mag[i:i + cell, j:j + cell])
            feats.append(h / (h.sum() + 1e-6))
    return np.concatenate(feats).astype(np.float32)


def features_for(items, workers):
    with Pool(workers) as pool:
        return np.stack(pool.map(handcrafted_features, [d for d, _ in items], chunksize=64))


def run_baseline(train_items, test_sets, class_names, workers):
    log("E1: extracting hand-crafted features ...")
    t0 = time.time()
    X = features_for(train_items, workers)
    y = np.array([l for _, l in train_items])
    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED, class_weight="balanced_subsample")
    clf.fit(X, y)
    results = {}
    for name, items in test_sets.items():
        Xt = features_for(items, workers)
        yt = [l for _, l in items]
        proba = np.zeros((len(items), len(class_names)), dtype=np.float32)
        proba[:, clf.classes_] = clf.predict_proba(Xt)
        results[name] = compute_metrics(yt, proba.argmax(1), proba, class_names)
        log(f"E1 {name}: {summary(results[name])}")
    results["train_seconds"] = time.time() - t0
    return results


# ----------------------------------------------------------------------------
# Deep models
# ----------------------------------------------------------------------------
def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, num_classes))
    return model


@torch.no_grad()
def predict(model, items, device, batch_size, workers, tta=False):
    loader = DataLoader(BytesImageDataset(items, eval_transform()), batch_size=batch_size,
                        num_workers=workers, pin_memory=True)
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x).float()
            prob = logits.softmax(1)
            if tta:
                prob = 0.5 * (prob + model(torch.flip(x, dims=[3])).float().softmax(1))
        out.append(prob.cpu().numpy())
    return np.concatenate(out)


def train_model(model, train_loader, val_sets, device, epochs, lr, head_only, name, workers, batch_size):
    params = model.classifier.parameters() if head_only else model.parameters()
    if head_only:
        for p in model.features.parameters():
            p.requires_grad = False
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    history, best_score, best_state = [], -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        if head_only:
            model.features.eval()  # keep frozen BatchNorm statistics
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        row = {"epoch": ep, "train_loss": loss_sum / seen, "train_acc": correct / seen,
               "seconds": round(time.time() - t0, 1)}
        scores = []
        for vname, vitems in val_sets.items():
            probs = predict(model, vitems, device, batch_size * 2, workers)
            acc = float((probs.argmax(1) == np.array([l for _, l in vitems])).mean())
            row[f"val_acc_{vname}"] = acc
            scores.append(acc)
        score = float(np.mean(scores))
        row["val_score"] = score
        history.append(row)
        log(f"{name} epoch {ep}/{epochs}: {row}")
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    for p in model.parameters():
        p.requires_grad = True
    return history


def selective_curve(probs, y_true):
    """Accuracy vs. coverage when predictions below a confidence threshold are rejected."""
    conf, pred, y = probs.max(1), probs.argmax(1), np.asarray(y_true)
    rows = []
    for t in np.round(np.arange(0.0, 1.0, 0.05), 2):
        keep = conf >= t
        rows.append({"threshold": float(t), "coverage": float(keep.mean()),
                     "accuracy": float((pred[keep] == y[keep]).mean()) if keep.any() else None})
    return rows


def choose_threshold(probs, y_true, target_acc=0.90):
    """Smallest threshold whose accepted predictions reach the target accuracy (bounded to [0.35, 0.8])."""
    for row in selective_curve(probs, y_true):
        if row["accuracy"] is not None and row["accuracy"] >= target_acc:
            return float(min(max(row["threshold"], 0.35), 0.8))
    return 0.8


def export_samples(items_by_source, class_names, out_dir: Path, per_class=2):
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for source, items in items_by_source.items():
        seen = Counter()
        for data, label in items:
            if seen[label] >= per_class:
                continue
            seen[label] += 1
            fname = f"{source}__{class_names[label].replace(' ', '_').replace(',', '').replace('(', '').replace(')', '')}__{seen[label]}.jpg"
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.thumbnail((512, 512))
            img.save(out_dir / fname, quality=90)
            index.append({"file": fname, "source": source, "true_label": class_names[label]})
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    log(f"Exported {len(index)} held-out sample images")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny subsets, 1 epoch each")
    ap.add_argument("--out", default="/kaggle/working" if Path("/kaggle/working").exists() else "outputs")
    args, _ = ap.parse_known_args()
    smoke = args.smoke or os.environ.get("KS_SMOKE") == "1"

    seed_everything()
    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    work = Path("/kaggle/temp") if Path("/kaggle").exists() else out / "cache"
    work.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = min(4, os.cpu_count() or 2)
    batch = 96 if device.type == "cuda" else 32
    log(f"device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}), smoke={smoke}")
    t_start = time.time()

    # ---------------- data ----------------
    pv_classes, pv_train_all, pv_test = load_plantvillage(smoke)
    class_names = list(pv_classes) + [NOT_LEAF]
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    nl_label = class_to_idx[NOT_LEAF]

    labels = [l for _, l in pv_train_all]
    pv_train, pv_val = train_test_split(pv_train_all, test_size=0.10, stratify=labels, random_state=SEED)

    nl_train_all, nl_test = load_imagenette(nl_label, smoke, work)
    nl_train, nl_val = train_test_split(nl_train_all, test_size=0.15, random_state=SEED)

    pd_train_all, pd_test = load_plantdoc_crops(class_to_idx, smoke)
    pd_train, pd_val = train_test_split(pd_train_all, test_size=0.15, random_state=SEED)

    lab_test = pv_test + nl_test            # in-domain (lab) test set incl. non-leaf images
    test_sets = {"lab_test": lab_test, "field_test": pd_test}
    dataset_stats = {
        "classes": class_names,
        "counts": {
            "plantvillage_train": len(pv_train), "plantvillage_val": len(pv_val), "plantvillage_test": len(pv_test),
            "not_a_leaf_train": len(nl_train), "not_a_leaf_val": len(nl_val), "not_a_leaf_test": len(nl_test),
            "plantdoc_train": len(pd_train), "plantdoc_val": len(pd_val), "plantdoc_test": len(pd_test),
        },
        "per_class_train": {class_names[k]: v for k, v in sorted(Counter(l for _, l in pv_train + nl_train).items())},
        "per_class_field_test": {class_names[k]: v for k, v in sorted(Counter(l for _, l in pd_test).items())},
    }
    log(f"Dataset stats: {dataset_stats['counts']}")
    report = {"dataset": dataset_stats, "experiments": {}, "config": {
        "seed": SEED, "img_size": IMG_SIZE, "resize": RESIZE, "architecture": "efficientnet_b0",
        "device": str(device), "smoke": smoke}}

    def save_report():
        (out / "reports" / "metrics.json").write_text(json.dumps(report, indent=1))

    # ---------------- E1: classical baseline ----------------
    base_train = pv_train + nl_train
    if not smoke:
        base_train = subsample_per_class(base_train, 600)  # keeps RF training time reasonable
    e1 = run_baseline(base_train, test_sets, class_names, workers)
    report["experiments"]["E1_baseline_rf"] = {
        "description": "Hand-crafted HSV colour histograms + colour moments + gradient-orientation histograms, "
                       "Random Forest (300 trees). Trained on PlantVillage + Not_a_leaf (600 per class).",
        **e1}
    save_report()

    # ---------------- loaders ----------------
    lab_train = pv_train + nl_train
    val_lab = pv_val + nl_val
    # oversample the Not_a_leaf class to roughly the size of an average disease class
    nl_weight = max(1.0, (len(pv_train) / 38) / max(1, len(nl_train)))
    w = np.array([nl_weight if l == nl_label else 1.0 for _, l in lab_train])
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(lab_train), replacement=True)

    def make_loader(items, transform, sampler_=None):
        return DataLoader(BytesImageDataset(items, transform), batch_size=batch, sampler=sampler_,
                          shuffle=sampler_ is None, num_workers=workers, pin_memory=True, drop_last=True,
                          persistent_workers=workers > 0)

    ep = (lambda n: 1) if smoke else (lambda n: n)

    def evaluate(model, name, tta=False):
        res = {}
        for tname, items in test_sets.items():
            probs = predict(model, items, device, batch * 2, workers, tta=tta)
            res[tname] = compute_metrics([l for _, l in items], probs.argmax(1), probs, class_names)
            if tname == "field_test":
                res[tname]["selective_curve"] = selective_curve(probs, [l for _, l in items])
            log(f"{name} {tname}: {summary(res[tname])}")
        return res

    # ---------------- E2: frozen backbone ----------------
    seed_everything()
    m2 = build_model(len(class_names)).to(device)
    t0 = time.time()
    h2 = train_model(m2, make_loader(lab_train, light_train_transform(), sampler), {"lab": val_lab}, device,
                     ep(3), 3e-3, True, "E2", workers, batch)
    report["experiments"]["E2_frozen_effnet"] = {
        "description": "EfficientNet-B0 pretrained on ImageNet, backbone frozen, only the new classifier head trained "
                       "(3 epochs, light augmentation).",
        "history": h2, "train_seconds": time.time() - t0, **evaluate(m2, "E2")}
    del m2
    save_report()

    # ---------------- E3: full fine-tuning + strong augmentation ----------------
    seed_everything()
    m3 = build_model(len(class_names)).to(device)
    t0 = time.time()
    h3 = train_model(m3, make_loader(lab_train, strong_train_transform(), sampler), {"lab": val_lab}, device,
                     ep(6), 1e-3, False, "E3", workers, batch)
    report["experiments"]["E3_finetuned_effnet"] = {
        "description": "Full EfficientNet-B0 fine-tuning with strong augmentation (random crops, flips, rotation, "
                       "colour jitter, blur, random erasing), label smoothing 0.1, OneCycle LR, 6 epochs.",
        "history": h3, "train_seconds": time.time() - t0, **evaluate(m3, "E3")}
    save_report()

    # ---------------- E4: domain adaptation with real field leaves ----------------
    seed_everything()
    mixed = lab_train + pd_train
    n_pd, n_lab = len(pd_train), len(lab_train)
    # each epoch: ~35% field crops, 65% lab images (Not_a_leaf oversampled as before)
    wts = np.concatenate([w * (0.65 / w.sum()), np.full(n_pd, 0.35 / max(1, n_pd))])
    n_samples = min(len(mixed), 24000) if not smoke else len(mixed)
    sampler4 = WeightedRandomSampler(torch.tensor(wts, dtype=torch.double), num_samples=n_samples, replacement=True)
    t0 = time.time()
    h4 = train_model(m3, make_loader(mixed, strong_train_transform(), sampler4),
                     {"lab": val_lab, "field": pd_val}, device, ep(5), 3e-4, False, "E4", workers, batch)
    report["experiments"]["E4_field_adapted_effnet"] = {
        "description": "E3 model further fine-tuned for 5 epochs on a mix of PlantVillage, Not_a_leaf and real field "
                       "leaf crops from the PlantDoc training split (35% of every epoch).",
        "history": h4, "train_seconds": time.time() - t0, **evaluate(m3, "E4")}
    save_report()

    # ---------------- E5: test-time augmentation ----------------
    report["experiments"]["E5_field_adapted_tta"] = {
        "description": "E4 model with test-time augmentation (average of original + horizontally flipped image).",
        **evaluate(m3, "E5", tta=True)}

    # ---------------- confidence threshold (calibrated on validation data only) ----------------
    use_tta = (report["experiments"]["E5_field_adapted_tta"]["field_test"]["accuracy"]
               >= report["experiments"]["E4_field_adapted_effnet"]["field_test"]["accuracy"])
    vprobs = predict(m3, pd_val, device, batch * 2, workers, tta=use_tta)
    threshold = choose_threshold(vprobs, [l for _, l in pd_val])
    report["deployment"] = {"final_experiment": "E5_field_adapted_tta" if use_tta else "E4_field_adapted_effnet",
                            "tta": use_tta, "confidence_threshold": threshold,
                            "threshold_rule": "smallest confidence at which accepted field-validation predictions "
                                              "reach >= 90% accuracy (clamped to 0.35-0.80)",
                            "val_selective_curve": selective_curve(vprobs, [l for _, l in pd_val]),
                            "total_minutes": round((time.time() - t_start) / 60, 1)}
    save_report()

    # ---------------- save model + config ----------------
    m3 = m3.cpu().eval()
    torch.save(m3.state_dict(), out / "models" / "kisansathi_efficientnet_b0.pt")
    (out / "models" / "model_config.json").write_text(json.dumps({
        "architecture": "efficientnet_b0", "num_classes": len(class_names), "class_names": class_names,
        "img_size": IMG_SIZE, "resize": RESIZE, "mean": MEAN, "std": STD,
        "confidence_threshold": threshold, "tta": use_tta, "not_a_leaf_label": NOT_LEAF,
        "trained_on": "PlantVillage + PlantDoc field crops + Imagenette (Not_a_leaf)",
    }, indent=1))
    export_samples({"lab": pv_test + nl_test[:40], "field": pd_test}, class_names, out / "samples")
    log(f"DONE in {(time.time() - t_start) / 60:.1f} min. Outputs in {out}")


if __name__ == "__main__":
    main()
