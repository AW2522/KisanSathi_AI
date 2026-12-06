"""How It Works page: problem, users, pipeline, dataset, algorithm justification and limitations."""

import json
from pathlib import Path

import streamlit as st

from utils.ui import hero, pct

ROOT = Path(__file__).resolve().parent.parent
lang = st.session_state.get("lang", "en")

hero("How KisanSathi AI works" if lang == "en" else "کسان ساتھی AI کیسے کام کرتا ہے",
     "From a phone photo of a leaf to a spoken treatment plan in Urdu.", pill="AI2002 · Path A")

st.markdown("""
### The problem
Smallholder farmers in Pakistan lose a large share of tomato, potato and maize yield to diseases such as
**late blight**, **early blight** and **leaf-curl virus** because they are recognised too late or misdiagnosed.
Existing diagnosis tools answer in English text with technical pesticide names, which excludes farmers who
mainly understand **spoken Urdu**.

**Users:** smallholder farmers, agriculture extension workers and agri-input dealers who advise farmers.

**Decision supported:** *which disease is this, how urgent is it, and what should I spray or do now?*
""")

st.markdown("### Pipeline")
NODE = 'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#1B4D3E", fillcolor="#EEF3EF"]; edge [color="#5F6B63"];'
st.markdown("**A. Offline training and evaluation** — `ml/train.py` (E1–E5) and `ml/train_v2.py` (E6–E7) on a Kaggle T4 GPU")
st.graphviz_chart(f"""
digraph T {{ rankdir=LR; bgcolor="transparent"; nodesep=0.25; {NODE}
  d1 [label="PlantVillage\n54k lab images\n38 classes"];
  d2 [label="PlantDoc\nreal field photos\n→ leaf crops"];
  d3 [label="Imagenette\n'Not a leaf'\nclass"];
  sp [label="Split\ntrain / val / test\n(field: per photo)"];
  aug [label="Field recipe\nleaves on real backgrounds\nphone blur · JPEG · crop"];
  tr [label="ConvNeXt-Tiny\ntransfer learning\n+ field-focused stage"];
  ev [label="Evaluation\naccuracy · precision\nrecall · F1 · confusion", fillcolor="#E7F4EA"];
  d1 -> sp; d2 -> sp; d3 -> sp; sp -> aug -> tr -> ev;
}}""", width="stretch")
st.markdown("**B. Live diagnosis** — Streamlit app on CPU")
st.graphviz_chart(f"""
digraph A {{ rankdir=LR; bgcolor="transparent"; nodesep=0.25; {NODE}
  in [label="Leaf photo\ncamera / upload", fillcolor="#FFF6E0"];
  pre [label="Pre-process\nEXIF fix · resize\ncrop 288 · normalise"];
  cnn [label="Trained CNN\n39-way softmax\n4-view TTA"];
  gate [label="Confidence\ngate", shape=diamond, fillcolor="#FFFFFF"];
  rej [label="Not a leaf /\nuncertain:\nretake photo", fillcolor="#FDECEA"];
  kb [label="Knowledge base\nUrdu + English\nseverity · treatment"];
  out [label="Diagnosis card\nUrdu voice advice\nGrad-CAM", fillcolor="#E7F4EA"];
  in -> pre -> cnn -> gate; gate -> kb [label=" ok"]; gate -> rej [label=" low / not leaf"]; kb -> out;
}}""", width="stretch")

st.markdown("""
### Why this algorithm
| Requirement of the problem | Why a fine-tuned CNN (ConvNeXt-Tiny) fits |
|---|---|
| Diseases differ by **local visual patterns**: concentric rings, rust pustules, mosaic, curling | Convolutions learn exactly these local texture and shape features; hand-crafted colour features cannot (see baseline E1). |
| Only ~54k labelled images | **Transfer learning** re-uses features learned on ImageNet-21k (14M photos), so far less data is needed than training from scratch. |
| Must run on a cheap laptop CPU | ConvNeXt-Tiny (28M parameters, 56 MB in half precision) classifies a photo in about 1 s on a laptop CPU, no GPU needed. Compared with the smaller EfficientNet-B0 of E1–E6 it gains several points on real field photos. |
| Real farm photos differ from lab photos | Lab leaves are cut out and pasted onto real field backgrounds, photos are degraded like phone pictures, and real field leaves (PlantDoc) make up half of every training batch. |
| Wrong advice is costly | Softmax confidence plus a calibrated threshold and a dedicated *Not a leaf* class let the app refuse to answer instead of guessing. |

**Input:** one RGB photo of a leaf. **Output:** one of 38 crop-disease/healthy classes (or *Not a leaf*) with a
probability, which is mapped to severity, treatment and prevention advice and spoken in Urdu.
""")

st.markdown("### Datasets")
st.markdown("""
| Dataset | Role | Size | Source |
|---|---|---|---|
| **PlantVillage** (Hughes & Salathé, 2015) | Main training and lab test set, 38 classes, 14 crops | 54,305 images (43,456 train / 10,849 test) | [Hugging Face](https://huggingface.co/datasets/BrandonFors/Plant-Diseases-PlantVillage-Dataset) · [paper](https://arxiv.org/abs/1511.08060) |
| **PlantDoc** (Singh et al., 2020) | Real field photos; leaves cropped with their bounding boxes and mapped to PlantVillage classes; used for field adaptation and the field test set | 2,578 photos | [Hugging Face](https://huggingface.co/datasets/agyaatcoder/PlantDoc) · [paper](https://doi.org/10.1145/3371158.3371196) |
| **Imagenette** (fast.ai) | Everyday objects used as the *Not a leaf* class | 3,800 images used (3,000 train / 800 test) | [Hugging Face mirror](https://huggingface.co/datasets/johnowhitaker/imagenette2-320) · [fast.ai](https://github.com/fastai/imagenette) |

**Pre-processing:** images are decoded to RGB, resized to 320 px on the short side and centre-cropped to 288×288
(at prediction time also mirrored, plus a whole-image view), then normalised with ImageNet mean/std. PlantVillage's
training split is divided 90/10 (stratified, seed 42) into train/validation, and PlantDoc's training photos 85/15
**per photo** for field validation. Both official test splits are used only once, for the final metrics.
""")

metrics = ROOT / "reports" / "metrics.json"
if metrics.exists():
    rep = json.loads(metrics.read_text(encoding="utf-8"))
    dep = rep.get("deployment", {})
    fin = rep["experiments"].get(dep.get("final_experiment", ""), {})
    if fin:
        st.info(f"**Current model:** {pct(fin['lab_test']['accuracy'], 2)} accuracy on the lab test set and "
                f"{pct(fin['field_test']['accuracy'])} on real field photos. See *Model Performance* for every metric.")

st.markdown("""
### Limitations
- **Field accuracy is lower than lab accuracy.** PlantDoc field photos are hard: cluttered backgrounds, several leaves,
  shadows and some noisy labels. The app shows *uncertain* instead of advice when the confidence is low.
- **Only the 14 crops in PlantVillage are covered.** Major Pakistani crops such as wheat, rice, cotton and sugarcane are not
  included yet; a leaf from those crops may be classified as *uncertain* or as the most similar known class.
- **One disease per photo.** Mixed infections and nutrient deficiencies are not modelled.
- **Advice is general guidance**, not a prescription; dosages must be checked on the product label or with an extension officer.
- Live voice synthesis needs the internet; the advisories for all classes are pre-generated so the demo also works offline.

### Future work
Collect and label Pakistani field photos (wheat rust, cotton leaf-curl virus, rice blast), add a leaf-segmentation step
before classification, and quantise the model for on-device Android inference.
""")
