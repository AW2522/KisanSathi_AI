"""
Core tests for KisanSathi AI.   Run:  python -m pytest -q

They check the contracts the app relies on: the knowledge base matches the model's
classes, every class has offline voice audio, inference returns a valid decision,
bad input is rejected, and the evaluation helpers compute what they claim.
"""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))

from utils import disease_detector as dd  # noqa: E402
from utils.i18n import STRINGS, t  # noqa: E402
from utils.knowledge import all_labels, get_info, load_kb, voice_script  # noqa: E402
from utils.tts_engine import voice_file_for  # noqa: E402

REQUIRED_FIELDS = {"crop_en", "crop_ur", "disease_en", "disease_ur", "category", "severity", "summary_en",
                   "summary_ur", "treatment_en", "treatment_ur", "prevention_en", "prevention_ur"}
needs_model = pytest.mark.skipif(not dd.is_model_available(), reason="trained model not present")


# ---------------------------------------------------------------- knowledge base
def test_kb_entries_complete_and_bilingual():
    for label in all_labels():
        info = get_info(label)
        assert REQUIRED_FIELDS <= info.keys(), label
        assert info["severity"] in load_kb()["_meta"]["severity_levels"], label
        assert len(info["treatment_en"]) == len(info["treatment_ur"]) > 0, label
        assert len(info["prevention_en"]) == len(info["prevention_ur"]), label


def test_unknown_label_is_an_error_not_a_silent_fallback():
    with pytest.raises(KeyError):
        get_info("Banana___made_up_disease")


@needs_model
def test_every_model_class_has_kb_entry_and_voice():
    classes = dd.load_config()["class_names"]
    assert set(classes) == set(all_labels())
    for label in classes:
        for lang in ("ur", "en"):
            assert voice_file_for(label, lang).exists(), f"missing {lang} voice for {label}"
            assert voice_script(label, lang).strip()


def test_i18n_has_both_languages():
    for key, entry in STRINGS.items():
        assert entry.get("en") and entry.get("ur"), key
    assert "45%" in t("uncertain_body", "en", conf="45%", thr="60%")


# ---------------------------------------------------------------- inference
def _jpeg(color=(40, 140, 60), size=(300, 260)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def test_invalid_image_rejected():
    with pytest.raises(dd.InvalidImageError):
        dd.to_pil(b"definitely not an image")


@needs_model
def test_predict_returns_valid_decision():
    p = dd.predict(_jpeg(), k=3)
    cfg = dd.load_config()
    assert p.label in cfg["class_names"]
    assert p.status in {"ok", "uncertain", "not_leaf"}
    assert len(p.top_k) == 3 and abs(p.top_k[0][1] - p.confidence) < 1e-9
    assert [x[1] for x in p.top_k] == sorted([x[1] for x in p.top_k], reverse=True)
    probs = dd.predict_proba(_jpeg())
    assert probs.shape == (cfg["num_classes"],) and abs(probs.sum() - 1) < 1e-4


@needs_model
def test_status_follows_threshold(monkeypatch):
    cfg = dict(dd.load_config())
    monkeypatch.setattr(dd, "load_config", lambda: {**cfg, "confidence_threshold": 1.01})
    p = dd.predict(_jpeg())
    assert p.status in {"uncertain", "not_leaf"}   # nothing can pass a threshold above 1


@needs_model
def test_gradcam_shape():
    img = dd.gradcam(_jpeg(size=(400, 300)))
    size = dd.load_config()["img_size"]
    assert img.size == (size, size)


# ---------------------------------------------------------------- evaluation helpers (ml/train.py)
def test_metrics_and_threshold_helpers():
    train = pytest.importorskip("train")
    names = ["a", "b", "c"]
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 2, 2, 2]
    probs = np.eye(3)[y_pred] * 0.9 + 0.05
    m = train.compute_metrics(y_true, np.array(y_pred), probs, names)
    assert m["accuracy"] == pytest.approx(5 / 6)
    assert m["recall_macro"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert np.array(m["confusion_matrix"]).sum() == 6

    conf_probs = np.array([[0.9, 0.1], [0.4, 0.6], [0.55, 0.45]])
    curve = train.selective_curve(conf_probs, [0, 0, 0])
    first = curve[0]
    assert first["coverage"] == 1.0 and first["accuracy"] == pytest.approx(2 / 3)
    assert train.choose_threshold(conf_probs, [0, 0, 0], target_acc=0.99) >= 0.35


def test_handcrafted_features_fixed_length():
    train = pytest.importorskip("train")
    a = train.handcrafted_features(_jpeg())
    b = train.handcrafted_features(_jpeg((200, 30, 30), (120, 500)))
    assert a.shape == b.shape and np.isfinite(a).all()


def test_metrics_report_schema_if_present():
    path = ROOT / "reports" / "metrics.json"
    if not path.exists():
        pytest.skip("no metrics yet")
    rep = json.loads(path.read_text(encoding="utf-8"))
    for name, exp in rep["experiments"].items():
        for ts in ("lab_test", "field_test"):
            for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "confusion_matrix"):
                assert k in exp[ts], (name, ts, k)
