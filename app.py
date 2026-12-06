"""
KisanSathi AI - Streamlit entry point.

Run with:  streamlit run app.py

Pages
-----
* Diagnose          - photo -> trained CNN -> disease, confidence, Urdu/English voice advice, Grad-CAM
* Model Performance - accuracy / precision / recall / F1, confusion matrix, experiment comparison
* How It Works      - problem, pipeline, dataset and model justification
"""

import streamlit as st

from utils.disease_detector import is_model_available, load_config, load_model
from utils.i18n import t
from utils.knowledge import get_info
from utils.ui import inject_css

st.set_page_config(page_title="KisanSathi AI — Crop Disease Diagnosis", page_icon="🌾",
                   layout="wide", initial_sidebar_state="expanded")
inject_css()

# ---------------------------------------------------------------- session defaults
st.session_state.setdefault("lang", "en")
st.session_state.setdefault("autoplay", True)
st.session_state.setdefault("show_gradcam", True)
st.session_state.setdefault("history", [])

with st.sidebar:
    st.markdown("### 🌾 KisanSathi AI")
    lang_choice = st.radio(f"🌐 {t('language', 'en')} / {t('language', 'ur')}", ["English", "اردو (Urdu)"],
                           index=0 if st.session_state.lang == "en" else 1, horizontal=True)
    st.session_state.lang = "en" if lang_choice == "English" else "ur"
    lang = st.session_state.lang

    st.session_state.autoplay = st.toggle(t("autoplay", lang), value=st.session_state.autoplay)
    st.session_state.show_gradcam = st.toggle(t("show_gradcam", lang), value=st.session_state.show_gradcam)

    st.divider()
    st.caption(t("model_status", lang))
    if is_model_available():
        cfg = load_config()
        with st.spinner("Loading AI model…"):
            load_model()  # cached for the process; makes the first diagnosis fast
        st.success(f"✅ {t('model_ready', lang)}\n\nEfficientNet-B0 · {cfg['num_classes']} classes", icon=None)
        crops = sorted({get_info(c)["crop_ur" if lang == "ur" else "crop_en"]
                        for c in cfg["class_names"] if c != cfg.get("not_a_leaf_label")})
        with st.expander(f"{t('supported_crops', lang)} ({len(crops)})"):
            st.write(" · ".join(crops))
    else:
        st.error(t("model_missing", lang))

pages = [
    st.Page("views/diagnose.py", title=t("nav_diagnose", st.session_state.lang), icon="🔍", default=True),
    st.Page("views/performance.py", title=t("nav_performance", st.session_state.lang), icon="📊"),
    st.Page("views/about.py", title=t("nav_about", st.session_state.lang), icon="ℹ️"),
]
st.navigation(pages).run()
