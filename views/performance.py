"""Model Performance page: every number here is read from reports/metrics.json written by ml/train.py."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from utils.knowledge import get_info
from utils.ui import SERIES, SERIES_LABEL, hero, kpi, pct

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "reports" / "metrics.json"
lang = st.session_state.get("lang", "en")

EXP_SHORT = {
    "E1_baseline_rf": "E1 · Random Forest (hand-crafted)",
    "E2_frozen_effnet": "E2 · EfficientNet frozen",
    "E3_finetuned_effnet": "E3 · EfficientNet fine-tuned",
    "E4_field_adapted_effnet": "E4 · + field adaptation",
    "E5_field_adapted_tta": "E5 · E4 + TTA",
    "E6_b0_field_recipe": "E6 · EfficientNet + field recipe",
    "E7_convnext_field_recipe": "E7 · ConvNeXt + field recipe",
    "E8_ensemble": "E8 · E6 + E7 ensemble",
}
EXP_COLORS = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1-3 (validated palette)
METRIC_NAMES = {"accuracy": "Accuracy", "precision_macro": "Precision (macro)", "recall_macro": "Recall (macro)",
                "f1_macro": "F1-score (macro)", "top3_accuracy": "Top-3 accuracy"}

hero("Model Performance" if lang == "en" else "ماڈل کی کارکردگی",
     "Measured on held-out test images the model never saw during training.", pill="Evidence of evaluation")
st.markdown('<div class="ks-note">🛡 <b>Expert view.</b> Exact scores for agri experts and evaluators. '
            'Farmers see the same result in plain words (Very sure / Fairly sure / Not sure).</div>',
            unsafe_allow_html=True)

if not METRICS.exists():
    st.warning("reports/metrics.json not found. Run `python ml/train.py` to train and evaluate the model.")
    st.stop()

report = json.loads(METRICS.read_text(encoding="utf-8"))
exps = report["experiments"]
dep = report.get("deployment", {})
final_key = dep.get("final_experiment", list(exps)[-1])
final = exps[final_key]
names = report["dataset"]["classes"]


def short(label: str) -> str:
    try:
        return get_info(label)["disease_en"]
    except KeyError:
        return label


# ---------------------------------------------------------------- headline KPIs
st.markdown(f"#### Deployed model: {EXP_SHORT.get(final_key, final_key)}")
base_field = exps.get("E3_finetuned_effnet", {}).get("field_test", {}).get("accuracy")
k = st.columns(5)
k[0].markdown(kpi(pct(final["lab_test"]["accuracy"], 2), "Accuracy · lab test set"), unsafe_allow_html=True)
k[1].markdown(kpi(pct(final["lab_test"]["f1_macro"], 2), "Macro F1 · lab test set"), unsafe_allow_html=True)
k[2].markdown(kpi(pct(final["field_test"]["accuracy"]), "Accuracy · real field photos",
                  f"+{(final['field_test']['accuracy'] - base_field) * 100:.1f} pts vs E3" if base_field else None),
              unsafe_allow_html=True)
k[3].markdown(kpi(pct(final["field_test"]["f1_macro"]), "Macro F1 · real field photos"), unsafe_allow_html=True)
k[4].markdown(kpi(pct(final["field_test"].get("top3_accuracy", 0)), "Top-3 accuracy · field photos"),
              unsafe_allow_html=True)
c = report["dataset"]["counts"]
st.caption(f"Lab test set: {c['plantvillage_test']:,} PlantVillage images + {c['not_a_leaf_test']:,} non-leaf images. "
           f"Field test set: {c['plantdoc_test']:,} leaves cropped from real farm photos (PlantDoc test split). "
           f"Confidence threshold used by the app: {pct(dep.get('confidence_threshold', 0.5), 0)}.")

tab_cmp, tab_cm, tab_cls, tab_train, tab_thr, tab_data = st.tabs(
    ["📈 Experiment comparison", "🔲 Confusion matrix", "📋 Per-class metrics", "⏱ Training curves",
     "🎚 Confidence threshold", "🗃 Dataset"])

# ---------------------------------------------------------------- comparison
with tab_cmp:
    metric = st.segmented_control("Metric", list(METRIC_NAMES), format_func=METRIC_NAMES.get,
                                  default="accuracy") or "accuracy"
    rows = []
    for key, e in exps.items():
        for ts in ("lab_test", "field_test"):
            if ts in e and metric in e[ts]:
                rows.append({"Experiment": EXP_SHORT.get(key, key), "Test set": SERIES_LABEL[ts],
                             "value": e[ts][metric]})
    df = pd.DataFrame(rows)
    order = [EXP_SHORT.get(k, k) for k in exps]
    chart = (alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.42})
             .encode(x=alt.X("Experiment:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=210)),
                     xOffset=alt.XOffset("Test set:N", sort=list(SERIES_LABEL.values())),
                     y=alt.Y("value:Q", title=METRIC_NAMES[metric], scale=alt.Scale(domain=[0, 1]),
                             axis=alt.Axis(format="%", grid=True, gridColor="#EEF0EE")),
                     color=alt.Color("Test set:N", scale=alt.Scale(domain=list(SERIES_LABEL.values()),
                                                                   range=list(SERIES.values())),
                                     legend=alt.Legend(orient="top", title=None, labelLimit=320)),
                     tooltip=["Experiment", "Test set", alt.Tooltip("value:Q", format=".2%", title=METRIC_NAMES[metric])])
             .properties(height=360))
    labels = chart.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("value:Q", format=".1%"),
                                                         color=alt.value("#3B4740"))   # text ink, not series colour
    st.altair_chart((chart + labels).configure_view(stroke=None), width="stretch")

    table = []
    for key, e in exps.items():
        for ts in ("lab_test", "field_test"):
            if ts in e:
                m = e[ts]
                table.append({"Experiment": EXP_SHORT.get(key, key), "Test set": SERIES_LABEL[ts], "n": m["n"],
                              **{METRIC_NAMES[x]: m.get(x) for x in METRIC_NAMES}})
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch",
                 column_config={v: st.column_config.NumberColumn(format="%.4f") for v in METRIC_NAMES.values()})

    with st.expander("What each experiment is"):
        for key, e in exps.items():
            st.markdown(f"**{EXP_SHORT.get(key, key)}** — {e.get('description', '')}")

    # automatic interpretation from the numbers
    st.markdown("##### Interpretation")
    pts = []
    e1, e2, e3 = exps.get("E1_baseline_rf"), exps.get("E2_frozen_effnet"), exps.get("E3_finetuned_effnet")
    e4 = exps.get("E4_field_adapted_effnet")
    def moved(a: float, b: float) -> str:
        """Direction-aware description of a change between two accuracies."""
        d = (b - a) * 100
        verb = "improves" if d > 0.05 else ("lowers" if d < -0.05 else "leaves unchanged")
        return f"{verb} accuracy from {pct(a)} to {pct(b)} ({d:+.1f} pts)"

    if e1 and e3:
        pts.append(f"**Classical ML vs. deep learning (lab test):** replacing hand-crafted features + Random Forest (E1) "
                   f"with a fine-tuned CNN (E3) {moved(e1['lab_test']['accuracy'], e3['lab_test']['accuracy'])}; on real "
                   f"field photos it {moved(e1['field_test']['accuracy'], e3['field_test']['accuracy'])}.")
    if e2 and e3:
        pts.append(f"**Frozen vs. fine-tuned backbone (lab test):** fine-tuning the whole network instead of only the head "
                   f"{moved(e2['lab_test']['accuracy'], e3['lab_test']['accuracy'])}.")
    if e3:
        gap = e3["lab_test"]["accuracy"] - e3["field_test"]["accuracy"]
        pts.append(f"**Domain shift:** the lab-trained model (E3) scores {pct(e3['lab_test']['accuracy'])} on lab images but "
                   f"{pct(e3['field_test']['accuracy'])} on real field photos (gap {gap * 100:.1f} pts) because PlantVillage photos "
                   f"have plain backgrounds and uniform lighting.")
    if e3 and e4:
        pts.append(f"**Field adaptation:** adding real field leaves to training (E4) "
                   f"{moved(e3['field_test']['accuracy'], e4['field_test']['accuracy'])} on the field test set, and "
                   f"{moved(e3['lab_test']['accuracy'], e4['lab_test']['accuracy'])} on the lab test set.")
    e5, e7 = exps.get("E5_field_adapted_tta"), exps.get("E7_convnext_field_recipe")
    if e5 and e7:
        pts.append(f"**Field recipe + stronger backbone:** pasting lab leaves onto real field backgrounds, phone-camera "
                   f"degradations, class-balanced field batches and ConvNeXt-Tiny (E7) "
                   f"{moved(e5['field_test']['accuracy'], e7['field_test']['accuracy'])} on real field photos compared "
                   f"with E5, and {moved(e5['lab_test']['accuracy'], e7['lab_test']['accuracy'])} on the lab test set.")
    nl = final["lab_test"]["per_class"].get("Not_a_leaf")
    if nl:
        pts.append(f"Non-leaf photos are rejected with recall {pct(nl['recall'])} and precision {pct(nl['precision'])}, "
                   f"so the app does not invent a disease for a random photo.")
    for p in pts:
        st.markdown(f"- {p}")

# ---------------------------------------------------------------- confusion matrix
with tab_cm:
    c1, c2, c3 = st.columns([2, 2, 1.3])
    exp_key = c1.selectbox("Model", list(exps), index=list(exps).index(final_key), format_func=lambda x: EXP_SHORT.get(x, x))
    ts = c2.selectbox("Test set", ["lab_test", "field_test"], format_func=SERIES_LABEL.get)
    normalize = c3.toggle("Row-normalised", value=True, help="Each row shows the share of that true class (recall).")
    cm = exps[exp_key][ts]["confusion_matrix"]
    present = [i for i in range(len(names)) if sum(cm[i]) > 0 or sum(r[i] for r in cm) > 0]
    cells = []
    for i in present:
        row_sum = sum(cm[i]) or 1
        for j in present:
            v = cm[i][j]
            cells.append({"True": short(names[i]), "Predicted": short(names[j]), "count": v,
                          "rate": v / row_sum, "value": v / row_sum if normalize else v})
    cdf = pd.DataFrame(cells)
    order = [short(names[i]) for i in present]
    size = max(380, 19 * len(present))
    heat = (alt.Chart(cdf).mark_rect(stroke="#FFFFFF", strokeWidth=1)
            .encode(x=alt.X("Predicted:N", sort=order, axis=alt.Axis(labelAngle=-60, labelLimit=170)),
                    y=alt.Y("True:N", sort=order, axis=alt.Axis(labelLimit=200)),
                    color=alt.Color("value:Q", scale=alt.Scale(scheme="blues", domainMin=0),
                                    legend=alt.Legend(title="share of row" if normalize else "count",
                                                      format=".0%" if normalize else "d")),
                    tooltip=["True", "Predicted", "count", alt.Tooltip("rate:Q", format=".1%", title="share of true class")])
            .properties(width=size, height=size))
    st.altair_chart(heat.configure_view(stroke=None), width="content")
    st.caption("Diagonal = correct predictions. Off-diagonal cells show which diseases are confused with each other.")

# ---------------------------------------------------------------- per-class
with tab_cls:
    c1, c2 = st.columns(2)
    exp_key2 = c1.selectbox("Model ", list(exps), index=list(exps).index(final_key),
                            format_func=lambda x: EXP_SHORT.get(x, x))
    ts2 = c2.selectbox("Test set ", ["lab_test", "field_test"], format_func=SERIES_LABEL.get)
    pc = exps[exp_key2][ts2]["per_class"]
    pdf = pd.DataFrame([{"Class": short(k), "Crop": get_info(k)["crop_en"] if k in names else "",
                         "Precision": v["precision"], "Recall": v["recall"], "F1": v["f1-score"],
                         "Support": int(v["support"])} for k, v in pc.items()]).sort_values("F1")
    st.dataframe(pdf, hide_index=True, width="stretch", height=520,
                 column_config={m: st.column_config.ProgressColumn(m, min_value=0, max_value=1, format="%.3f")
                                for m in ("Precision", "Recall", "F1")})
    st.caption("Sorted with the weakest classes first. Precision = of the leaves predicted as this class, how many were right; "
               "Recall = of the leaves that truly have this class, how many were found.")

# ---------------------------------------------------------------- training curves
with tab_train:
    rows = []
    curve_keys = ("E3_finetuned_effnet", "E4_field_adapted_effnet", "E6_b0_field_recipe", "E7_convnext_field_recipe")
    for key in curve_keys:
        # v2 runs restart the epoch count in each stage, so number the epochs continuously
        for n, h in enumerate(exps.get(key, {}).get("history", []), start=1):
            for col, lbl in (("val_acc_lab", "lab validation"), ("val_acc_field", "field validation")):
                if col in h:
                    rows.append({"Run": EXP_SHORT[key], "Validation set": lbl, "Epoch": n,
                                 "Accuracy": h[col], "Train loss": h["train_loss"]})
    if rows:
        tdf = pd.DataFrame(rows)
        runs = list(dict.fromkeys(tdf["Run"]))
        palette = (EXP_COLORS + ["#f2a600"])[:len(runs)]          # one hue per experiment
        line = (alt.Chart(tdf).mark_line(point=alt.OverlayMarkDef(size=50, filled=True), strokeWidth=2)
                .encode(x=alt.X("Epoch:O"), y=alt.Y("Accuracy:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="%")),
                        color=alt.Color("Run:N", scale=alt.Scale(domain=runs, range=palette),
                                        legend=alt.Legend(orient="top", title=None, labelLimit=260)),
                        strokeDash=alt.StrokeDash("Validation set:N",
                                                  scale=alt.Scale(domain=["lab validation", "field validation"],
                                                                  range=[[1, 0], [5, 3]]),
                                                  legend=alt.Legend(orient="top", title=None)),
                        detail="Validation set:N",
                        tooltip=["Run", "Validation set", "Epoch", alt.Tooltip("Accuracy:Q", format=".2%"),
                                 alt.Tooltip("Train loss:Q", format=".4f")])
                .properties(height=340))
        st.altair_chart(line.configure_view(stroke=None), width="stretch")
        st.caption("Validation accuracy after each epoch (solid = lab, dashed = field); the best epoch's weights are kept. "
                   "For E6/E7, epochs 11–13 are the field-focused second stage, and field validation uses whole photos "
                   "the model never trained on (per-photo split), so it is stricter than E3/E4's.")
        secs = {EXP_SHORT[k]: exps[k].get("train_seconds") for k in exps if exps[k].get("train_seconds")}
        st.caption("Training time (GPU): " + " · ".join(f"{k}: {v / 60:.1f} min" for k, v in secs.items()))

# ---------------------------------------------------------------- threshold
with tab_thr:
    curve = final["field_test"].get("selective_curve") or []
    if curve:
        sdf = pd.DataFrame([{"Threshold": r["threshold"], "Measure": m, "value": r[k]}
                            for r in curve for k, m in (("accuracy", "Accuracy of accepted predictions"),
                                                        ("coverage", "Share of photos answered"))
                            if r[k] is not None])
        thr = dep.get("confidence_threshold", 0.5)
        lines = (alt.Chart(sdf).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40, filled=True))
                 .encode(x=alt.X("Threshold:Q", axis=alt.Axis(format="%")),
                         y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                         color=alt.Color("Measure:N", scale=alt.Scale(range=EXP_COLORS[:2]),
                                         legend=alt.Legend(orient="top", title=None)),
                         tooltip=["Measure", alt.Tooltip("Threshold:Q", format=".0%"), alt.Tooltip("value:Q", format=".1%")]))
        rule = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(strokeDash=[4, 4], color="#16231D").encode(x="t:Q")
        st.altair_chart((lines + rule).properties(height=340).configure_view(stroke=None), width="stretch")
        st.caption(f"Field test set. When the top-1 confidence is below the threshold (dashed line, {pct(thr, 0)}) the app "
                   f"says 'not sure, retake the photo' instead of giving advice. The threshold was chosen on validation data: "
                   f"{dep.get('threshold_rule', '')}.")

# ---------------------------------------------------------------- dataset
with tab_data:
    cdf = pd.DataFrame([{"Split": k.replace("_", " "), "Images": v} for k, v in report["dataset"]["counts"].items()])
    st.dataframe(cdf, hide_index=True, width="stretch")
    per = report["dataset"].get("per_class_train", {})
    if per:
        bdf = pd.DataFrame([{"Class": short(k), "Training images": v} for k, v in per.items()])
        bar = (alt.Chart(bdf).mark_bar(cornerRadiusEnd=4, color="#257de0")
               .encode(y=alt.Y("Class:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
                       x=alt.X("Training images:Q"), tooltip=["Class", "Training images"])
               .properties(height=max(300, 17 * len(bdf)), title="Training images per class (lab + non-leaf)"))
        st.altair_chart(bar.configure_view(stroke=None), width="stretch")
    cfg = report.get("config", {})
    st.caption(f"Seed {cfg.get('seed')} · input {cfg.get('img_size')}px · trained on {cfg.get('device')} · "
               f"total pipeline time {dep.get('total_minutes', '?')} min")
