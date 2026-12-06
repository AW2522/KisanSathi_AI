"""Diagnose page: leaf photo -> trained model -> diagnosis, voice advisory, treatment and Grad-CAM."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import streamlit as st

from utils.disease_detector import (InvalidImageError, ModelNotAvailableError, gradcam, load_config, predict,
                                    to_pil)
from utils.i18n import t
from utils.knowledge import CATEGORY_UR, SEVERITY_COLORS, SEVERITY_UR, disclaimer, get_info, voice_script
from utils.tts_engine import advisory_audio
from utils.ui import bullet_list, esc, hero, pct

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "assets" / "test_samples"
lang = st.session_state.get("lang", "en")
UR = lang == "ur"


# ---------------------------------------------------------------- cached model calls
@st.cache_data(show_spinner=False, max_entries=64)
def run_prediction(image_bytes: bytes) -> dict:
    return asdict(predict(image_bytes, k=3))


@st.cache_data(show_spinner=False, max_entries=32)
def run_gradcam(image_bytes: bytes):
    return gradcam(image_bytes)


@st.cache_data(show_spinner=False)
def load_samples() -> list[dict]:
    index = SAMPLES_DIR / "index.json"
    if not index.exists():
        return []
    items = json.loads(index.read_text(encoding="utf-8"))
    return [s for s in items if (SAMPLES_DIR / s["file"]).exists()]


def label_text(label: str) -> str:
    info = get_info(label)
    return f"{info['crop_ur']} — {info['disease_ur']}" if UR else info["disease_en"]


hero(t("app_title", lang), t("tagline", lang), pill="EfficientNet-B0 · PlantVillage + PlantDoc")

col_in, col_out = st.columns([1, 1.35], gap="large")

# ---------------------------------------------------------------- 1. input
image_bytes, source_name, true_label = None, None, None
with col_in:
    st.markdown(f'<div class="ks-step">{t("step1", lang)}</div>', unsafe_allow_html=True)
    options = {"upload": f"📁 {t('tab_upload', lang)}", "camera": f"📷 {t('tab_camera', lang)}",
               "samples": f"🧪 {t('tab_samples', lang)}"}
    mode = st.segmented_control("input", list(options), format_func=options.get, default="upload",
                                label_visibility="collapsed") or "upload"

    if mode == "upload":
        up = st.file_uploader(t("upload_label", lang), type=["jpg", "jpeg", "png", "webp"])
        if up is not None:
            image_bytes, source_name = up.getvalue(), up.name
    elif mode == "camera":
        cam = st.camera_input(t("camera_label", lang))
        if cam is not None:
            image_bytes, source_name = cam.getvalue(), "camera"
    else:
        samples = load_samples()
        if not samples:
            st.info("No test images found in assets/test_samples.")
        else:
            st.caption(t("samples_help", lang))
            src = st.radio(t("sample_source", lang), ["field", "lab"], horizontal=True,
                           format_func=lambda s: t("src_field" if s == "field" else "src_lab", lang))
            pool = [s for s in samples if s["source"] == src]
            choice = st.selectbox(t("sample_pick", lang), range(len(pool)),
                                  format_func=lambda i: f"{label_text(pool[i]['true_label'])}  ·  #{i + 1}")
            picked = pool[choice]
            image_bytes = (SAMPLES_DIR / picked["file"]).read_bytes()
            source_name, true_label = picked["file"], picked["true_label"]

    if image_bytes:
        try:
            st.image(to_pil(image_bytes), width="stretch",
                     caption=f"{t('true_label', lang)}: {label_text(true_label)}" if true_label else None)
        except InvalidImageError:
            st.error(t("bad_image", lang))
            image_bytes = None
    st.caption(f"💡 {t('photo_tips', lang)}")

# ---------------------------------------------------------------- 2. diagnosis
class _StopDiagnosis(Exception):
    """Ends the diagnosis column early without stopping the whole page."""


try:
    with col_out:
        st.markdown(f'<div class="ks-step">{t("step2", lang)}</div>', unsafe_allow_html=True)

        if not image_bytes:
            st.markdown(f"""<div class="ks-card ks-empty"><div class="big">🍃</div>
                <div>{esc(t('empty_state', lang))}</div>
                <div class="ks-steps"><div><b>📸</b>{'تصویر' if UR else 'Photo'}</div>
                <div><b>🧠</b>{'AI تشخیص' if UR else 'AI diagnosis'}</div>
                <div><b>🔊</b>{'آواز میں مشورہ' if UR else 'Voice advice'}</div></div></div>""",
                        unsafe_allow_html=True)
            raise _StopDiagnosis

        try:
            with st.spinner(t("analyzing", lang)):
                pred = run_prediction(image_bytes)
        except ModelNotAvailableError as exc:
            st.error(str(exc))
            raise _StopDiagnosis
        except InvalidImageError:
            st.error(t("bad_image", lang))
            raise _StopDiagnosis

        label, conf, status, thr = pred["label"], pred["confidence"], pred["status"], pred["threshold"]
        info = get_info(label)

        # record history once per distinct image
        digest = hashlib.sha1(image_bytes).hexdigest()[:12]
        hist = st.session_state.history
        if not hist or hist[-1]["id"] != digest:
            hist.append({"id": digest, "time": time.strftime("%H:%M:%S"), "image": source_name or "-",
                         "prediction": info["disease_en"], "confidence": round(conf * 100, 1), "status": status,
                         "true_label": get_info(true_label)["disease_en"] if true_label else ""})

        def confidence_bar(value: float) -> str:
            return (f'<div class="ks-conf"><div class="ks-conf-row"><span>{t("confidence", lang)}</span>'
                    f'<b>{pct(value)}</b></div><div class="ks-bar"><span style="width:{value * 100:.1f}%"></span>'
                    f'<div class="thr" style="left:{thr * 100:.1f}%" title="threshold {pct(thr, 0)}"></div></div></div>')

        def alternatives(top_k) -> str:
            rows = "".join(f'<div class="ks-alt"><span>{esc(label_text(l))}</span><b style="text-align:right">{pct(p)}</b>'
                           f'<div class="ks-bar"><span style="width:{p * 100:.1f}%"></span></div></div>' for l, p in top_k)
            return f'<div class="ks-muted" style="margin-top:.6rem">{t("top3", lang)}</div>{rows}'

        def play_voice(lbl: str) -> None:
            st.markdown(f"**🔊 {t('voice', lang)}**")
            audio = advisory_audio(lbl, voice_script(lbl, lang), lang)
            if audio:
                st.audio(str(audio), format="audio/mp3", autoplay=st.session_state.get("autoplay", True))
            else:
                st.caption(t("voice_unavailable", lang))

        verdict = ""
        if true_label:
            ok = true_label == label
            verdict = (f'<span class="ks-chip {"ks-ok" if ok else "ks-bad"}">'
                       f'{"✔ " + t("correct", lang) if ok else "✘ " + t("incorrect", lang)}</span>')

        if status == "not_leaf":
            st.markdown(f"""<div class="ks-alert err"><h4>🚫 {t('notleaf_title', lang)}</h4>
                <div>{esc(info['summary_ur' if UR else 'summary_en'])}</div></div>""", unsafe_allow_html=True)
            st.markdown(bullet_list(info["treatment_ur" if UR else "treatment_en"], rtl=UR), unsafe_allow_html=True)
            st.markdown(confidence_bar(conf) + verdict, unsafe_allow_html=True)
            play_voice(label)

        elif status == "uncertain":
            st.markdown(f"""<div class="ks-alert warn"><h4>⚠️ {t('uncertain_title', lang)}</h4>
                <div>{esc(t('uncertain_body', lang, conf=pct(conf), thr=pct(thr, 0)))}</div></div>""",
                        unsafe_allow_html=True)
            st.markdown('<div class="ks-card">' + confidence_bar(conf) + alternatives(pred["top_k"]) + verdict + "</div>",
                        unsafe_allow_html=True)

        else:
            sev = info["severity"]
            sev_txt = SEVERITY_UR.get(sev, sev) if UR else sev
            title = (f'<div class="ks-urdu-title">{esc(info["disease_ur"])}</div>'
                     f'<div class="ks-result-sub">{esc(info["disease_en"])}</div>') if UR else (
                    f'<div class="ks-result-title">{esc(info["disease_en"])}</div>'
                    f'<div class="ks-result-sub ks-urdu" style="text-align:left;direction:rtl">{esc(info["disease_ur"])}</div>')
            st.markdown(f"""<div class="ks-card">
                <span class="ks-chip">🌱 {esc(info['crop_ur' if UR else 'crop_en'])}</span>
                <span class="ks-chip">🧬 {esc(CATEGORY_UR.get(info['category'], info['category']) if UR else info['category'])}</span>
                <span class="ks-badge" style="background:{SEVERITY_COLORS.get(sev, '#666')}">⚑ {t('severity', lang)}: {esc(sev_txt)}</span>
                {verdict}
                {title}
                <div class="{'ks-urdu' if UR else ''}">{esc(info['summary_ur' if UR else 'summary_en'])}</div>
                {confidence_bar(conf)}
                {alternatives(pred['top_k'][1:])}
                <div class="ks-muted" style="margin-top:.5rem">⏱ {t('latency', lang)}: {pred['latency_s'] * 1000:.0f} ms · CPU</div>
                </div>""", unsafe_allow_html=True)
            play_voice(label)

            tab_names = [f"💊 {t('treatment', lang)}"]
            if info["prevention_en"]:
                tab_names.append(f"🛡️ {t('prevention', lang)}")
            if st.session_state.get("show_gradcam", True):
                tab_names.append(f"🔬 {t('explain', lang)}")
            tabs = st.tabs(tab_names)
            with tabs[0]:
                st.markdown(bullet_list(info["treatment_ur" if UR else "treatment_en"], rtl=UR), unsafe_allow_html=True)
            if info["prevention_en"]:
                with tabs[1]:
                    st.markdown(bullet_list(info["prevention_ur" if UR else "prevention_en"], rtl=UR),
                                unsafe_allow_html=True)
            if st.session_state.get("show_gradcam", True):
                with tabs[-1]:
                    c1, c2 = st.columns(2)
                    cfg = load_config()
                    base = to_pil(image_bytes)
                    c1.image(base, caption=t("your_photo", lang), width="stretch")
                    with st.spinner("Grad-CAM…"):
                        c2.image(run_gradcam(image_bytes), caption=t("attention", lang), width="stretch")
                    st.caption(t("gradcam_caption", lang) + f" · input {cfg['img_size']}×{cfg['img_size']}")
            st.caption(f"ⓘ {disclaimer(lang)}")

except _StopDiagnosis:
    pass

# ---------------------------------------------------------------- history
if st.session_state.history:
    st.divider()
    h1, h2 = st.columns([6, 1])
    h1.markdown(f"#### 🗂 {t('history', lang)}")
    if h2.button(t("clear_history", lang)):
        st.session_state.history = []
        st.rerun()
    st.dataframe([{k: v for k, v in r.items() if k != "id"} for r in reversed(st.session_state.history)],
                 width="stretch", hide_index=True,
                 column_config={"confidence": st.column_config.ProgressColumn("confidence %", min_value=0,
                                                                              max_value=100, format="%.1f")})
