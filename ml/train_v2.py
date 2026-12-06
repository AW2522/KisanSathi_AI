"""
KisanSathi AI - v2 training: closing the lab -> field gap (experiments E6-E8)
=============================================================================

E1-E5 (ml/train.py) reached 99.7 % on lab photos but 66 % on real field photos. The
error analysis showed three causes this script targets:

1. Domain shift - 80 % of training images are PlantVillage studio photos (one leaf,
   plain background).          -> *background replacement*: each studio leaf is cut out
                                  and pasted onto a real field background (PlantDoc
                                  training photos), plus phone-camera degradations.
2. Too few field examples, unevenly spread over classes.
                               -> half of every batch is field crops, class-balanced.
3. Small low-resolution model. -> option to train ConvNeXt-Tiny (ImageNet-21k) at 288 px.

It also fixes a known evaluation flaw: the PlantDoc *validation* split is now made per
photo (no crop of a validation photo is in training), so threshold calibration is honest.
Test sets are exactly the same as E1-E5 (PlantVillage test + Imagenette test, PlantDoc test).

    python ml/train_v2.py --arch efficientnet_b0     # E6: same model, new data recipe
    python ml/train_v2.py --arch convnext_tiny       # E7: stronger model, new data recipe
    python ml/train_v2.py --arch convnext_tiny --smoke

Outputs in --out:  models/<arch>.pt (fp16 state dict), reports/metrics_<arch>.json,
reports/probs_<arch>.npz (per-view test/validation probabilities, used by ml/evaluate_v2.py
for the ensemble E8 and the confidence threshold).

On Kaggle this file is run as a single script: ml/build_kernel.py inlines ml/train.py above it.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

try:  # local run; on Kaggle train.py is inlined above this file by ml/build_kernel.py
    from train import (MEAN, NOT_LEAF, PD_REPO, PLANTDOC_TO_PV, SEED, STD, _bbox_to_xyxy, _detect_bbox_format,
                       build_model, compute_metrics, hf_parquet, load_imagenette, load_plantvillage, log,
                       seed_everything, selective_curve, summary)
except ImportError:
    pass

ARCHS = {
    "efficientnet_b0": {"img": 224, "resize": 256, "lr": 1e-3, "batch": 96, "epochs": (10, 3)},
    "convnext_tiny": {"img": 288, "resize": 320, "lr": 3e-4, "batch": 48, "epochs": (10, 3),
                      "timm": "convnext_tiny.fb_in22k_ft_in1k"},
}
VIEWS = ("center", "center_flip", "full", "full_flip")


def build_model_v2(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "efficientnet_b0":
        return build_model(num_classes, pretrained)
    import timm
    return timm.create_model(ARCHS[arch]["timm"], pretrained=pretrained, num_classes=num_classes, drop_path_rate=0.1)


# ----------------------------------------------------------------------------
# PlantDoc with photo ids (per-photo split) and field backgrounds
# ----------------------------------------------------------------------------
def load_plantdoc_grouped(class_to_idx, smoke: bool, n_backgrounds: int = 2500):
    """Leaf crops as (bytes, label, photo_id), plus downscaled *training* photos used as backgrounds."""
    files = {"train": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
             "test": ["data/test-00000-of-00001.parquet"]}
    out, backgrounds = {}, []
    for split, names in files.items():
        crops = []
        for fi, name in enumerate(names):
            rows = pq.read_table(hf_parquet(PD_REPO, name)).to_pylist()
            if smoke:
                rows = rows[:60]
            fmt = _detect_bbox_format(rows)
            for ri, r in enumerate(rows):
                try:
                    img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
                except Exception:
                    continue
                photo_id = f"{split}-{fi}-{ri}"
                if split == "train" and len(backgrounds) < n_backgrounds:
                    bg = img.copy()
                    bg.thumbnail((512, 512))
                    buf = io.BytesIO()
                    bg.save(buf, format="JPEG", quality=88)
                    backgrounds.append(buf.getvalue())
                sx = img.width / float(r["width"] or img.width)
                sy = img.height / float(r["height"] or img.height)
                obj = r["objects"]
                for b, area, cat in zip(obj["bbox"], obj["area"], obj["category"]):
                    key = str(cat).strip().lower()
                    if key not in PLANTDOC_TO_PV:
                        continue
                    x0, y0, x1, y1 = _bbox_to_xyxy(b, area, fmt)
                    x0, x1, y0, y1 = x0 * sx, x1 * sx, y0 * sy, y1 * sy
                    w, h = x1 - x0, y1 - y0
                    if w < 40 or h < 40:          # same rule as E1-E5, so the test set is identical
                        continue
                    pad_x, pad_y = 0.08 * w, 0.08 * h
                    box = (max(0, x0 - pad_x), max(0, y0 - pad_y), min(img.width, x1 + pad_x), min(img.height, y1 + pad_y))
                    buf = io.BytesIO()
                    img.crop(box).save(buf, format="JPEG", quality=92)
                    crops.append((buf.getvalue(), class_to_idx[PLANTDOC_TO_PV[key]], photo_id))
        out[split] = crops
        log(f"PlantDoc {split}: {len(crops)} leaf crops from {len({c[2] for c in crops})} photos")
    log(f"Field backgrounds: {len(backgrounds)}")
    return out["train"], out["test"], backgrounds


def split_by_photo(crops, val_frac=0.15, seed=SEED):
    photos = sorted({c[2] for c in crops})
    rng = random.Random(seed)
    rng.shuffle(photos)
    val_photos = set(photos[:int(len(photos) * val_frac)])
    train = [(b, l) for b, l, p in crops if p not in val_photos]
    val = [(b, l) for b, l, p in crops if p in val_photos]
    return train, val


# ----------------------------------------------------------------------------
# Background replacement
# ----------------------------------------------------------------------------
def leaf_mask(img: Image.Image) -> np.ndarray | None:
    """Soft foreground mask of a PlantVillage leaf (uniform studio background), or None if unreliable."""
    from scipy import ndimage
    small = img.resize((128, 128))
    rgb = np.asarray(small, dtype=np.float32)
    border = np.concatenate([rgb[:3].reshape(-1, 3), rgb[-3:].reshape(-1, 3),
                             rgb[:, :3].reshape(-1, 3), rgb[:, -3:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    spread = np.median(np.abs(border - bg), axis=0).mean()
    if spread > 25:                               # background not uniform enough to cut out safely
        return None
    dist = np.linalg.norm(rgb - bg, axis=2)
    fg = dist > max(38.0, 4 * spread)
    fg = ndimage.binary_opening(fg, iterations=1)
    labels, n = ndimage.label(fg)
    if n == 0:
        return None
    sizes = ndimage.sum(fg, labels, range(1, n + 1))
    fg = labels == (1 + int(np.argmax(sizes)))
    fg = ndimage.binary_fill_holes(ndimage.binary_closing(fg, iterations=2))
    frac = fg.mean()
    if not 0.12 < frac < 0.92:
        return None
    mask = Image.fromarray((fg * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    return np.asarray(mask.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32) / 255.0


def paste_on_background(img: Image.Image, mask: np.ndarray, bg_bytes: bytes, rng: random.Random) -> Image.Image:
    W, H = img.size
    bg = Image.open(io.BytesIO(bg_bytes)).convert("RGB")
    s = rng.uniform(0.5, 1.0) * min(bg.size)          # random square region of the field photo
    x, y = rng.uniform(0, bg.width - s), rng.uniform(0, bg.height - s)
    canvas = bg.crop((int(x), int(y), int(x + s), int(y + s))).resize((W, H))
    scale = rng.uniform(0.72, 1.0)          # leaf stays dominant: backgrounds may show other leaves
    lw, lh = int(W * scale), int(H * scale)
    leaf = img.resize((lw, lh))
    m = Image.fromarray((mask * 255).astype(np.uint8)).resize((lw, lh))
    ox, oy = rng.randint(0, W - lw), rng.randint(0, H - lh)
    canvas.paste(leaf, (ox, oy), m)
    return canvas


class FieldSimDataset(Dataset):
    """items: (bytes, label, kind) with kind 'pv' (studio, may get a field background), 'field' or 'other'."""

    def __init__(self, items, transform, backgrounds, p_bg=0.6, seed=SEED):
        self.items, self.transform, self.backgrounds, self.p_bg = items, transform, backgrounds, p_bg
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        data, label, kind = self.items[i]
        img = Image.open(io.BytesIO(data)).convert("RGB")
        rng = random.Random()
        if kind == "pv" and self.backgrounds and rng.random() < self.p_bg:
            mask = leaf_mask(img)
            if mask is not None:
                img = paste_on_background(img, mask, rng.choice(self.backgrounds), rng)
        return self.transform(img), label


class JpegDegrade:
    """Phone-camera style degradation: low resolution and JPEG compression."""

    def __init__(self, p=0.4):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        w, h = img.size
        f = random.uniform(0.35, 0.8)
        img = img.resize((max(32, int(w * f)), max(32, int(h * f)))).resize((w, h))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(25, 70))
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def train_transform(size):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.4, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(25),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.35, hue=0.04),
        JpegDegrade(0.4),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.25),
        T.RandomGrayscale(p=0.03),
        T.ToTensor(), T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])


def view_transform(view, size, resize):
    if view.startswith("center"):
        base = [T.Resize(resize), T.CenterCrop(size)]
    else:                                              # whole image squashed to a square: nothing is cropped away
        base = [T.Resize((size, size))]
    flip = [T.RandomHorizontalFlip(p=1.0)] if view.endswith("flip") else []
    return T.Compose(base + flip + [T.ToTensor(), T.Normalize(MEAN, STD)])


class SimpleDataset(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.transform(Image.open(io.BytesIO(self.items[i][0])).convert("RGB")), self.items[i][1]


@torch.no_grad()
def predict_views(model, items, device, size, resize, batch, workers, views=VIEWS):
    model.eval()
    out = {}
    for v in views:
        loader = DataLoader(SimpleDataset(items, view_transform(v, size, resize)), batch_size=batch,
                            num_workers=workers, pin_memory=True)
        probs = []
        for x, _ in loader:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                probs.append(model(x.to(device, non_blocking=True)).float().softmax(1).cpu().numpy())
        out[v] = np.concatenate(probs)
    return out


def combine(view_probs, views):
    return np.mean([view_probs[v] for v in views], axis=0)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train_stage(model, loader, val_sets, device, epochs, lr, name, cfg, workers, history):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05 if "timm" in cfg else 1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for x, y in loader:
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
        row = {"stage": name, "epoch": ep, "train_loss": loss_sum / seen, "train_acc": correct / seen,
               "seconds": round(time.time() - t0, 1)}
        for vname, vitems in val_sets.items():
            p = predict_views(model, vitems, device, cfg["img"], cfg["resize"], cfg["batch"] * 2, workers, ("center",))
            row[f"val_acc_{vname}"] = float((p["center"].argmax(1) == np.array([l for _, l in vitems])).mean())
        # model selection favours the field (the weak domain) but must not lose the lab domain
        row["val_score"] = 0.35 * row["val_acc_lab"] + 0.65 * row["val_acc_field"]
        history.append(row)
        log(f"{name} epoch {ep}/{epochs}: {row}")
        if row["val_score"] > best:
            best, best_state = row["val_score"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best


def make_sampler(items, field_share, nl_label, n_samples, nl_boost):
    """Lab images share (1-field_share) of each epoch, field crops field_share, class-balanced (1/sqrt(n))."""
    kinds = np.array([k for _, _, k in items])
    labels = np.array([l for _, l, _ in items])
    w = np.zeros(len(items))
    lab = kinds != "field"
    lw = np.where(labels[lab] == nl_label, nl_boost, 1.0)
    w[lab] = lw / lw.sum() * (1 - field_share)
    field_idx = np.where(~lab)[0]
    counts = Counter(labels[field_idx].tolist())
    fw = np.array([1.0 / np.sqrt(counts[l]) for l in labels[field_idx]])
    w[field_idx] = fw / fw.sum() * field_share
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=n_samples, replacement=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default=os.environ.get("KS_ARCH", "convnext_tiny"), choices=list(ARCHS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="/kaggle/working" if Path("/kaggle/working").exists() else "outputs_v2")
    args, _ = ap.parse_known_args()
    smoke = args.smoke or os.environ.get("KS_SMOKE") == "1"
    arch, cfg = args.arch, dict(ARCHS[args.arch])

    seed_everything()
    out = Path(args.out)
    for d in ("models", "reports"):
        (out / d).mkdir(parents=True, exist_ok=True)
    work = Path("/kaggle/temp") if Path("/kaggle").exists() else out / "cache"
    work.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = min(4, os.cpu_count() or 2)
    if device.type != "cuda":
        cfg["batch"] = 16
    log(f"arch={arch} device={device} smoke={smoke} cfg={cfg}")
    t_start = time.time()

    # ---------------- data (same sources and test sets as E1-E5) ----------------
    from sklearn.model_selection import train_test_split
    pv_classes, pv_train_all, pv_test = load_plantvillage(smoke)
    class_names = list(pv_classes) + [NOT_LEAF]
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    nl_label = class_to_idx[NOT_LEAF]
    pv_train, pv_val = train_test_split(pv_train_all, test_size=0.10, stratify=[l for _, l in pv_train_all],
                                        random_state=SEED)
    nl_train_all, nl_test = load_imagenette(nl_label, smoke, work)
    nl_train, nl_val = train_test_split(nl_train_all, test_size=0.15, random_state=SEED)
    pd_crops, pd_test_g, backgrounds = load_plantdoc_grouped(class_to_idx, smoke)
    pd_train, pd_val = split_by_photo(pd_crops)
    pd_test = [(b, l) for b, l, _ in pd_test_g]
    log(f"PlantDoc per-photo split: train {len(pd_train)}, val {len(pd_val)}, test {len(pd_test)}")

    test_sets = {"lab_test": pv_test + nl_test, "field_test": pd_test}
    val_sets = {"lab": pv_val + nl_val, "field": pd_val}

    # quick check of the leaf cut-out on real training images
    sample = random.Random(SEED).sample(pv_train, min(400, len(pv_train)))
    ok = sum(leaf_mask(Image.open(io.BytesIO(b)).convert("RGB")) is not None for b, _ in sample)
    log(f"Leaf cut-out succeeded on {ok}/{len(sample)} PlantVillage images")

    items = ([(b, l, "pv") for b, l in pv_train] + [(b, l, "other") for b, l in nl_train] +
             [(b, l, "field") for b, l in pd_train])
    nl_boost = max(1.0, (len(pv_train) / 38) / max(1, len(nl_train)))
    n_per_epoch = len(items) if smoke else 24000
    ep_a, ep_b = (1, 1) if smoke else cfg["epochs"]

    def loader(field_share, p_bg):
        ds = FieldSimDataset(items, train_transform(cfg["img"]), backgrounds, p_bg=p_bg)
        return DataLoader(ds, batch_size=cfg["batch"], sampler=make_sampler(items, field_share, nl_label, n_per_epoch, nl_boost),
                          num_workers=workers, pin_memory=True, drop_last=True, persistent_workers=workers > 0)

    model = build_model_v2(arch, len(class_names)).to(device)
    history = []
    t0 = time.time()
    train_stage(model, loader(0.5, 0.6), val_sets, device, ep_a, cfg["lr"], "A-mixed", cfg, workers, history)
    train_stage(model, loader(0.7, 0.6), val_sets, device, ep_b, cfg["lr"] / 5, "B-field", cfg, workers, history)
    train_seconds = time.time() - t0

    # ---------------- evaluation (all views saved for E8 / threshold) ----------------
    probs, results = {}, {}
    for name, its in {**test_sets, "val_field": pd_val, "val_lab": val_sets["lab"]}.items():
        pv = predict_views(model, its, device, cfg["img"], cfg["resize"], cfg["batch"] * 2, workers)
        for v, p in pv.items():
            probs[f"{name}__{v}"] = p.astype(np.float16)
        probs[f"{name}__y"] = np.array([l for _, l in its], dtype=np.int16)
    for combo, views in {"single": ("center",), "tta2": ("center", "center_flip"), "tta4": VIEWS}.items():
        results[combo] = {}
        for tname in test_sets:
            p = np.mean([probs[f"{tname}__{v}"].astype(np.float32) for v in views], axis=0)
            y = probs[f"{tname}__y"]
            m = compute_metrics(y, p.argmax(1), p, class_names)
            if tname == "field_test":
                m["selective_curve"] = selective_curve(p, y)
            results[combo][tname] = m
            log(f"{arch} {combo} {tname}: {summary(m)}")

    np.savez_compressed(out / "reports" / f"probs_{arch}.npz", **probs)
    report = {
        "arch": arch, "config": cfg, "smoke": smoke, "history": history, "train_seconds": train_seconds,
        "data": {"plantvillage_train": len(pv_train), "not_a_leaf_train": len(nl_train), "plantdoc_train": len(pd_train),
                 "plantdoc_val_per_photo": len(pd_val), "field_backgrounds": len(backgrounds),
                 "leaf_cutout_success": f"{ok}/{len(sample)}"},
        "results": results, "class_names": class_names, "total_minutes": round((time.time() - t_start) / 60, 1),
    }
    (out / "reports" / f"metrics_{arch}.json").write_text(json.dumps(report, indent=1))
    model = model.cpu().eval().half()
    torch.save(model.state_dict(), out / "models" / f"{arch}.pt")
    log(f"DONE {arch} in {report['total_minutes']} min")


if __name__ == "__main__":
    main()
