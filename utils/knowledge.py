"""
Disease knowledge base (data/remedies_urdu.json): names, severity, treatment and
prevention advice in Urdu and English, keyed by the model's class labels.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "remedies_urdu.json"

SEVERITY_COLORS = {          # status palette: reserved for urgency, always shown with a text label
    "None": "#1E8E3E",
    "Low": "#7CB342",
    "Medium": "#F2A600",
    "High": "#E8710A",
    "Critical": "#D93025",
}
CATEGORY_UR = {"Fungal": "فنگس", "Bacterial": "بیکٹیریا", "Viral": "وائرس", "Pest": "کیڑا",
               "Healthy": "صحت مند", "Rejected": "نامنظور"}
SEVERITY_UR = {"None": "کوئی خطرہ نہیں", "Low": "کم", "Medium": "درمیانہ", "High": "زیادہ", "Critical": "انتہائی خطرناک"}


@lru_cache(maxsize=1)
def load_kb() -> dict:
    return json.loads(KB_PATH.read_text(encoding="utf-8"))


def disclaimer(lang: str) -> str:
    return load_kb()["_meta"]["disclaimer_ur" if lang == "ur" else "disclaimer_en"]


def get_info(label: str) -> dict:
    """Exact lookup by model label. Raises KeyError if the knowledge base is out of sync with the model."""
    kb = load_kb()
    if label not in kb:
        raise KeyError(f"No knowledge-base entry for class '{label}'")
    return kb[label]


def all_labels() -> list[str]:
    return [k for k in load_kb() if not k.startswith("_")]


def display_name(label: str, lang: str) -> str:
    info = get_info(label)
    return info["disease_ur"] if lang == "ur" else info["disease_en"]


def voice_script(label: str, lang: str) -> str:
    """Text that is spoken to the farmer: diagnosis, short explanation and the first treatment steps."""
    info = get_info(label)
    if lang == "ur":
        steps = " ".join(info["treatment_ur"][:2])
        return f"{info['summary_ur']} {steps}"
    steps = " ".join(info["treatment_en"][:2])
    return f"Diagnosis: {info['disease_en']}. {info['summary_en']} {steps}"
