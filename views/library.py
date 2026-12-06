"""Disease Library: every class the model knows, with a real example photo, urgency and advice."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import streamlit as st

from utils import farm
from utils.knowledge import CATEGORY_UR, all_labels, get_info, voice_script
from utils.session import L, lang
from utils.tts_engine import advisory_audio
from utils.ui import bullet_list, esc, level_pill

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "assets" / "test_samples"
LANG = lang()
UR = LANG == "ur"


def short(text: str, limit: int = 110) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0].rstrip(".,;") + "…"


@st.cache_data(show_spinner=False)
def example_photos() -> dict[str, str]:
    """One held-out lab photo per class, as a data URI."""
    index = SAMPLES / "index.json"
    if not index.exists():
        return {}
    out = {}
    for item in json.loads(index.read_text(encoding="utf-8")):
        if item["source"] == "lab" and item["true_label"] not in out and (SAMPLES / item["file"]).exists():
            out[item["true_label"]] = "data:image/jpeg;base64," + base64.b64encode((SAMPLES / item["file"]).read_bytes()).decode()
    return out


labels = [l for l in all_labels() if l != "Not_a_leaf"]
photos = example_photos()

st.markdown(f'<div class="ks-greet"><h1>{L("Disease library", "بیماریوں کی معلومات")}</h1>'
            f'<p>{L(f"All {len(labels)} leaf conditions the AI knows. Compare the pictures with your own leaf.", f"اے آئی کی پہچانی ہوئی تمام {len(labels)} حالتیں۔ تصویروں کا اپنے پتے سے موازنہ کریں۔")}</p></div>',
            unsafe_allow_html=True)
st.write("")

crops = sorted({get_info(l)["crop_en"] for l in labels})
c1, c2, c3 = st.columns([2, 2, 2])
query = c1.text_input(L("Search", "تلاش"), value=st.session_state.pop("library_query", ""),
                      placeholder=L("e.g. blight, tomato, rust", "مثلاً جھلساؤ، ٹماٹر"))
crop = c2.selectbox(L("Crop", "فصل"), ["*"] + crops,
                    format_func=lambda c: L(f"All {len(crops)} crops", "تمام فصلیں") if c == "*" else
                    (next(get_info(l)["crop_ur"] for l in labels if get_info(l)["crop_en"] == c) if UR else c))
levels = c3.multiselect(L("Urgency", "شدت"), ["ok", "watch", "act"], default=["ok", "watch", "act"],
                        format_func=lambda k: farm.level_text(k, LANG)[0])

q = query.strip().lower()
shown = []
for l in labels:
    info = get_info(l)
    level = farm.level_for(l, "ok")
    text = " ".join([info["crop_en"], info["disease_en"], info["crop_ur"], info["disease_ur"], info["category"]]).lower()
    if (crop == "*" or info["crop_en"] == crop) and level in levels and (not q or q in text):
        shown.append((l, info, level))

if not shown:
    st.info(L("Nothing matches. The AI only knows the 14 crops listed in the filter.",
              "کچھ نہیں ملا۔ اے آئی صرف فہرست والی ۱۴ فصلیں جانتا ہے۔"))

for start in range(0, len(shown), 4):
    cols = st.columns(4)
    for col, (l, info, level) in zip(cols, shown[start:start + 4]):
        with col:
            img = photos.get(l)
            cat = CATEGORY_UR.get(info["category"], info["category"]) if UR else info["category"]
            img_html = f'<img src="{img}" alt="">' if img else ""
            st.markdown(f'<div class="ks-lib">{img_html}<div class="b">'
                        f'<div style="margin-bottom:.3rem">{level_pill(level, LANG)}</div>'
                        f'<div class="c">{esc(info["crop_ur" if UR else "crop_en"])} · {esc(cat)}</div>'
                        f'<div class="n">{esc(info["disease_en"])}</div><div class="u">{esc(info["disease_ur"])}</div>'
                        f'<div class="d">{esc(short(info["summary_ur"] if UR else info["summary_en"]))}</div></div></div>',
                        unsafe_allow_html=True)
            with st.popover(L("Treatment & voice", "علاج اور آواز"), width="stretch"):
                st.markdown(f"**{esc(info['disease_ur'] if UR else info['disease_en'])}**")
                audio = advisory_audio(l, voice_script(l, LANG), LANG)
                if audio:
                    st.audio(str(audio), format="audio/mp3")
                st.markdown(f"**{L('What to do', 'کیا کریں')}**")
                st.markdown(bullet_list(info["treatment_ur" if UR else "treatment_en"], rtl=UR), unsafe_allow_html=True)
                if info["prevention_en"]:
                    st.markdown(f"**{L('Prevention', 'بچاؤ')}**")
                    st.markdown(bullet_list(info["prevention_ur" if UR else "prevention_en"], rtl=UR),
                                unsafe_allow_html=True)
    st.write("")

st.caption(L(f"Showing {len(shown)} of {len(labels)}. Only crops the AI was trained on are listed. Photos are held-out test images.",
             f"{len(labels)} میں سے {len(shown)}۔ صرف وہ فصلیں جن پر اے آئی کی تربیت ہوئی۔"))
