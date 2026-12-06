"""
Builds report/slide figures and a Markdown results table from reports/metrics.json.

    python ml/make_figures.py        # -> reports/figures/*.png, reports/results_table.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.knowledge import get_info  # noqa: E402

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SHORT = {"E1_baseline_rf": "E1 RF baseline", "E2_frozen_effnet": "E2 frozen CNN",
         "E3_finetuned_effnet": "E3 fine-tuned CNN", "E4_field_adapted_effnet": "E4 + field data",
         "E5_field_adapted_tta": "E5 E4 + TTA", "E6_b0_field_recipe": "E6 B0 + field recipe",
         "E7_convnext_field_recipe": "E7 ConvNeXt + recipe", "E8_ensemble": "E8 ensemble E6+E7"}
METRICS = [("accuracy", "Accuracy"), ("precision_macro", "Precision"), ("recall_macro", "Recall"),
           ("f1_macro", "F1 (macro)")]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#EEEEEE", "axes.axisbelow": True})


def name(label: str) -> str:
    try:
        return get_info(label)["disease_en"]
    except KeyError:
        return label


def comparison(exps):
    keys = list(exps)
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(max(12, 1.6 * len(keys) * 2), 4.4), sharey=True)
    for ax, (metric, title) in zip(axes, [("accuracy", "Accuracy"), ("f1_macro", "Macro F1-score")]):
        for off, (ts, color, lbl) in zip((-0.2, 0.2), (("lab_test", BLUE, "Lab test"), ("field_test", ORANGE, "Field test"))):
            vals = [exps[k][ts][metric] for k in keys]
            bars = ax.bar(x + off, vals, 0.38, color=color, label=lbl)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center", fontsize=7)
        ax.set_xticks(x, [SHORT.get(k, k) for k in keys], rotation=25, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "model_comparison.png", dpi=180)
    plt.close(fig)


def confusion(exp, ts, classes, fname, title):
    cm = np.array(exp[ts]["confusion_matrix"], dtype=float)
    present = [i for i in range(len(classes)) if cm[i].sum() > 0 or cm[:, i].sum() > 0]
    cm = cm[np.ix_(present, present)]
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    labels = [name(classes[i]) for i in present]
    n = len(present)
    fig, ax = plt.subplots(figsize=(0.32 * n + 4, 0.32 * n + 3))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n), labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.grid(False)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.03, label="share of true class")
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=180)
    plt.close(fig)


def curves(exps):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for key, color in (("E2_frozen_effnet", BLUE), ("E3_finetuned_effnet", ORANGE), ("E4_field_adapted_effnet", AQUA),
                       ("E6_b0_field_recipe", "#8E44AD"), ("E7_convnext_field_recipe", "#C0392B")):
        hist = exps.get(key, {}).get("history", [])
        if not hist:
            continue
        epochs = list(range(1, len(hist) + 1))          # v2 runs have two stages; number epochs continuously
        ax.plot(epochs, [h["val_acc_lab"] for h in hist], "-o", color=color, lw=2, ms=3,
                label=f"{SHORT[key]} · lab val")
        if "val_acc_field" in hist[0]:
            ax.plot(epochs, [h["val_acc_field"] for h in hist], "--s", color=color, lw=2, ms=3,
                    label=f"{SHORT[key]} · field val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=180)
    plt.close(fig)


def threshold(final, thr):
    curve = [r for r in final["field_test"].get("selective_curve", []) if r["accuracy"] is not None]
    if not curve:
        return
    t = [r["threshold"] for r in curve]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, [r["accuracy"] for r in curve], "-o", color=BLUE, lw=2, label="Accuracy of answered photos")
    ax.plot(t, [r["coverage"] for r in curve], "-s", color=ORANGE, lw=2, label="Share of photos answered")
    ax.axvline(thr, color="#333333", ls="--", lw=1)
    ax.text(thr + 0.01, 0.05, f"deployed threshold {thr:.0%}", fontsize=8)
    ax.set_xlabel("Confidence threshold")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Field test: accuracy vs. coverage")
    fig.tight_layout()
    fig.savefig(FIG / "confidence_threshold.png", dpi=180)
    plt.close(fig)


def per_class_f1(final, ts, fname, title):
    pc = sorted(final[ts]["per_class"].items(), key=lambda kv: kv[1]["f1-score"])
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(pc) + 1.2))
    ax.barh([name(k) for k, _ in pc], [v["f1-score"] for _, v in pc], color=BLUE)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=180)
    plt.close(fig)


def table(exps):
    lines = ["| Experiment | Test set | n | " + " | ".join(t for _, t in METRICS) + " | Top-3 |",
             "|---|---|---|" + "---|" * (len(METRICS) + 1)]
    for key, e in exps.items():
        for ts, lbl in (("lab_test", "Lab"), ("field_test", "Field")):
            m = e[ts]
            top3 = f"{m['top3_accuracy']:.4f}" if "top3_accuracy" in m else "-"
            lines.append(f"| {SHORT.get(key, key)} | {lbl} | {m['n']} | " +
                         " | ".join(f"{m[k]:.4f}" for k, _ in METRICS) + f" | {top3} |")
    (REPORTS / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    rep = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    FIG.mkdir(parents=True, exist_ok=True)
    exps, classes = rep["experiments"], rep["dataset"]["classes"]
    dep = rep.get("deployment", {})
    final = exps[dep.get("final_experiment", list(exps)[-1])]
    comparison(exps)
    confusion(final, "lab_test", classes, "confusion_lab.png", "Deployed model - lab test set (row-normalised)")
    confusion(final, "field_test", classes, "confusion_field.png", "Deployed model - field test set (row-normalised)")
    curves(exps)
    threshold(final, dep.get("confidence_threshold", 0.5))
    per_class_f1(final, "field_test", "per_class_f1_field.png", "Per-class F1 - field test set")
    per_class_f1(final, "lab_test", "per_class_f1_lab.png", "Per-class F1 - lab test set")
    table(exps)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
