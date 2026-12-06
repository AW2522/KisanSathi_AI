"""
Combines the v2 training runs (ml/train_v2.py) into experiments E6-E8 and the deployed model.

    python ml/evaluate_v2.py <run_dir> [<run_dir> ...] [--deploy]

Each run_dir holds models/<arch>.pt, reports/metrics_<arch>.json and reports/probs_<arch>.npz.

* E6  EfficientNet-B0, new data recipe        (effect of the data changes alone)
* E7  ConvNeXt-Tiny (ImageNet-21k), new recipe (effect of a stronger model)
* E8  Ensemble of E6 + E7                      (weights chosen on validation)

Every choice (test-time views, ensemble weight, confidence threshold, deployed experiment) is made
on the *validation* sets only; the test sets are used once, for reporting.
With --deploy the weights are copied to models/ and models/model_config.json is rewritten.
Results are merged into reports/metrics.json next to E1-E5.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
from train import compute_metrics, selective_curve  # noqa: E402

VIEW_SETS = {"single": ("center",), "tta2": ("center", "center_flip"), "tta4": ("center", "center_flip", "full", "full_flip")}
SIZES = {"efficientnet_b0": (224, 256), "convnext_tiny": (288, 320)}
NAMES = {"efficientnet_b0": "E6_b0_field_recipe", "convnext_tiny": "E7_convnext_field_recipe"}
DESCRIPTIONS = {
    "efficientnet_b0": "EfficientNet-B0 trained with the field recipe: studio leaves cut out and pasted on real field "
                       "backgrounds, phone-camera degradations, 50% class-balanced field crops per epoch, then a "
                       "field-focused stage; per-photo PlantDoc validation split.",
    "convnext_tiny": "ConvNeXt-Tiny pretrained on ImageNet-21k, 288 px input, same field recipe as E6.",
}
TARGET_ACC = 0.90


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def threshold_for(p, y, target=TARGET_ACC):
    """Smallest confidence threshold whose accepted validation predictions reach the target accuracy."""
    for row in selective_curve(p, y):
        if row["accuracy"] is not None and row["accuracy"] >= target:
            return float(min(max(row["threshold"], 0.35), 0.85))
    return 0.85


def at_threshold(p, y, t):
    keep = p.max(1) >= t
    return {"threshold": t, "coverage": float(keep.mean()),
            "accuracy_when_confident": float((p.argmax(1)[keep] == y[keep]).mean()) if keep.any() else None}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    deploy = "--deploy" in sys.argv
    runs = {}
    for d in map(Path, args):
        for mfile in (d / "reports").glob("metrics_*.json"):
            meta = json.loads(mfile.read_text())
            arch = meta["arch"]
            runs[arch] = {"dir": d, "meta": meta, "probs": dict(np.load(d / "reports" / f"probs_{arch}.npz"))}
    if not runs:
        sys.exit("no runs found")
    class_names = next(iter(runs.values()))["meta"]["class_names"]

    def get(arch, split, views):
        P = runs[arch]["probs"]
        return np.mean([P[f"{split}__{v}"].astype(np.float32) for v in views], axis=0), P[f"{split}__y"].astype(int)

    report = json.loads((ROOT / "reports" / "metrics.json").read_text())
    candidates = {}

    # ---------- single models: pick test-time views on validation ----------
    for arch, run in runs.items():
        best = max(VIEW_SETS, key=lambda k: 0.65 * acc(*get(arch, "val_field", VIEW_SETS[k])) +
                                            0.35 * acc(*get(arch, "val_lab", VIEW_SETS[k])))
        candidates[NAMES[arch]] = {"members": [(arch, 1.0)], "views": VIEW_SETS[best], "view_set": best,
                                   "description": DESCRIPTIONS[arch], "history": run["meta"]["history"],
                                   "train_seconds": run["meta"]["train_seconds"]}

    # ---------- E8 ensemble: weight chosen on validation ----------
    if len(runs) >= 2 and {"efficientnet_b0", "convnext_tiny"} <= set(runs):
        vs = VIEW_SETS["tta2"]
        best_w, best_s = 0.5, -1
        for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
            pf = w * get("convnext_tiny", "val_field", vs)[0] + (1 - w) * get("efficientnet_b0", "val_field", vs)[0]
            pl = w * get("convnext_tiny", "val_lab", vs)[0] + (1 - w) * get("efficientnet_b0", "val_lab", vs)[0]
            s = 0.65 * acc(pf, get("convnext_tiny", "val_field", vs)[1]) + 0.35 * acc(pl, get("convnext_tiny", "val_lab", vs)[1])
            if s > best_s:
                best_w, best_s = float(w), s
        candidates["E8_ensemble"] = {"members": [("convnext_tiny", best_w), ("efficientnet_b0", round(1 - best_w, 2))],
                                     "views": vs, "view_set": "tta2",
                                     "description": f"Average of E7 (weight {best_w}) and E6 (weight {1 - best_w:.1f}) "
                                                    "probabilities, centre crop + mirror image; weight chosen on validation."}

    def combined(cand, split):
        ps, y, ws = [], None, 0.0
        for arch, w in cand["members"]:
            if w == 0:
                continue
            p, y = get(arch, split, cand["views"])
            ps.append(w * p)
            ws += w
        return np.sum(ps, axis=0) / ws, y

    # ---------- evaluate every candidate ----------
    for name, cand in candidates.items():
        pv, yv = combined(cand, "val_field")
        t = threshold_for(pv, yv)
        res = {"description": cand["description"], "view_set": cand["view_set"],
               "members": [{"arch": a, "weight": w} for a, w in cand["members"]],
               "validation": {"field_acc": acc(pv, yv), "lab_acc": acc(*combined(cand, "val_lab")),
                              "threshold": t, "selective_curve": selective_curve(pv, yv)}}
        if "history" in cand:
            res["history"], res["train_seconds"] = cand["history"], cand["train_seconds"]
        for split in ("lab_test", "field_test"):
            p, y = combined(cand, split)
            m = compute_metrics(y, p.argmax(1), p, class_names)
            if split == "field_test":
                m["selective_curve"] = selective_curve(p, y)
                m["at_threshold"] = at_threshold(p, y, t)
            res[split] = m
        report["experiments"][name] = res
        ft, lt = res["field_test"], res["lab_test"]
        conf_acc = ft["at_threshold"]["accuracy_when_confident"]
        conf_acc = "n/a" if conf_acc is None else f"{conf_acc:.4f}"
        print(f"{name:28s} views={cand['view_set']:6s} val_field={res['validation']['field_acc']:.3f} "
              f"| TEST lab acc={lt['accuracy']:.4f} f1={lt['f1_macro']:.4f} | field acc={ft['accuracy']:.4f} "
              f"f1={ft['f1_macro']:.4f} top3={ft['top3_accuracy']:.4f} | thr={t:.2f} "
              f"cover={ft['at_threshold']['coverage']:.3f} acc@thr={conf_acc}")

    # ---------- deployment choice: best validation score, lab accuracy must stay >= 99% on validation ----------
    def score(name):
        v = report["experiments"][name]["validation"]
        return 0.65 * v["field_acc"] + 0.35 * v["lab_acc"] if v["lab_acc"] >= 0.99 else -1

    chosen = max(candidates, key=score)
    print(f"\nChosen on validation: {chosen}")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=1))
    print("reports/metrics.json updated with", ", ".join(candidates))

    if not deploy:
        print("(dry run: pass --deploy to install the chosen model into models/)")
        return
    if score(chosen) < 0:
        sys.exit(f"Not deploying: no candidate reaches 99% lab validation accuracy (best: {chosen}).")
    cand, exp = candidates[chosen], report["experiments"][chosen]
    member_cfg = []
    for arch, w in cand["members"]:
        if w == 0:
            continue
        shutil.copy2(runs[arch]["dir"] / "models" / f"{arch}.pt", ROOT / "models" / f"{arch}.pt")
        member_cfg.append({"arch": arch, "weights": f"{arch}.pt", "img_size": SIZES[arch][0],
                           "resize": SIZES[arch][1], "weight": w})
    old = json.loads((ROOT / "models" / "model_config.json").read_text())
    cfg = {"architecture": member_cfg[0]["arch"], "num_classes": len(class_names), "class_names": class_names,
           "img_size": member_cfg[0]["img_size"], "resize": member_cfg[0]["resize"],
           "mean": old["mean"], "std": old["std"], "members": member_cfg, "views": list(cand["views"]),
           "tta": len(cand["views"]) > 1, "confidence_threshold": exp["validation"]["threshold"],
           "not_a_leaf_label": old.get("not_a_leaf_label", "Not_a_leaf"), "deployed_experiment": chosen,
           "trained_on": "PlantVillage (+ field-background replacement) + PlantDoc field crops + Imagenette (Not_a_leaf)"}
    (ROOT / "models" / "model_config.json").write_text(json.dumps(cfg, indent=1))
    train_min = sum(runs[a]["meta"]["train_seconds"] for a, w in cand["members"] if w) / 60
    report["deployment"].update({"final_experiment": chosen, "tta": cfg["tta"], "views": cfg["views"],
                                 "confidence_threshold": cfg["confidence_threshold"],
                                 "val_selective_curve": exp["validation"]["selective_curve"],
                                 "total_minutes": round(train_min, 1),
                                 "threshold_rule": "smallest confidence at which accepted field-validation "
                                                   "predictions (per-photo split) reach >= 90% accuracy",
                                 "selection_rule": "highest 0.65*field + 0.35*lab validation accuracy, "
                                                   "lab validation accuracy >= 99%"})
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=1))
    print("Deployed", chosen, "->", [m["weights"] for m in member_cfg])


if __name__ == "__main__":
    main()
