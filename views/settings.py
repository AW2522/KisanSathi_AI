"""Settings: profile, language & voice, PIN change and data deletion."""

from __future__ import annotations

import streamlit as st

from utils import db
from utils.session import L, auth_error_text, current_user, lang, sign_out

user = current_user()
guest = user["phone"].startswith("guest-")

st.markdown(f'<div class="ks-greet"><h1>{L("Settings", "ترتیبات")}</h1>'
            f'<p>{L("Your profile, language, voice and data.", "آپ کی پروفائل، زبان، آواز اور ڈیٹا")}</p></div>',
            unsafe_allow_html=True)
st.write("")

left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.markdown(f"**{L('Profile', 'پروفائل')}**")
        with st.form("profile", border=False):
            name = st.text_input(L("Name", "نام"), value=user["name"], max_chars=60)
            role = st.radio(L("I am a…", "میں ہوں…"), ["farmer", "expert"], index=0 if user["role"] == "farmer" else 1,
                            horizontal=True, format_func=lambda r: L("🌾 Farmer", "🌾 کسان") if r == "farmer"
                            else L("📊 Agri expert", "📊 ماہرِ زراعت"),
                            help=L("Experts also see exact confidence scores and timings.",
                                   "ماہرین کو اعتماد کے درست نمبر بھی نظر آتے ہیں"))
            language = st.radio(L("Language", "زبان"), ["en", "ur"], index=0 if lang() == "en" else 1, horizontal=True,
                                format_func=lambda c: "English" if c == "en" else "اردو")
            if st.form_submit_button(L("Save", "محفوظ کریں"), type="primary"):
                try:
                    db.update_user(user["id"], name=name, role=role, lang=language)
                    st.session_state.lang = language
                    st.rerun()
                except db.AuthError as exc:
                    st.error(auth_error_text(str(exc)))

    with st.container(border=True):
        st.markdown(f"**{L('Voice & display', 'آواز اور نمائش')}**")
        st.session_state.autoplay = st.toggle(L("Play voice advice automatically", "آواز خود بخود چلائیں"),
                                              value=st.session_state.get("autoplay", True))
        st.session_state.show_gradcam = st.toggle(L("Show where the AI looked (Grad-CAM)", "اے آئی کی توجہ دکھائیں"),
                                                  value=st.session_state.get("show_gradcam", True))

with right:
    if not guest:
        with st.container(border=True):
            st.markdown(f"**{L('Change PIN', 'پن تبدیل کریں')}**")
            with st.form("pin", border=False, clear_on_submit=True):
                old = st.text_input(L("Current PIN", "موجودہ پن"), type="password", max_chars=4)
                new1 = st.text_input(L("New PIN", "نیا پن"), type="password", max_chars=4)
                new2 = st.text_input(L("Repeat new PIN", "نیا پن دوبارہ"), type="password", max_chars=4)
                if st.form_submit_button(L("Change PIN", "پن تبدیل کریں")):
                    if new1 != new2:
                        st.error(L("The new PINs do not match.", "نئے پن ایک جیسے نہیں"))
                    else:
                        try:
                            db.change_pin(user["id"], old, new1)
                            st.success(L("PIN changed.", "پن تبدیل ہو گیا"))
                        except db.AuthError as exc:
                            st.error(auth_error_text(str(exc)))

    with st.container(border=True):
        st.markdown(f"**{L('Your data', 'آپ کا ڈیٹا')}**")
        st.caption(L("Scans and photos are stored only in this app's database and are visible only to you.",
                     "معائنے اور تصاویر صرف آپ کو نظر آتی ہیں۔"))
        confirm = st.checkbox(L("I understand this permanently deletes my account and all my scans.",
                                "میں سمجھتا ہوں کہ اس سے میرا اکاؤنٹ اور تمام معائنے ہمیشہ کے لیے حذف ہو جائیں گے۔"))
        if st.button(L("Delete my account", "اکاؤنٹ حذف کریں"), disabled=not confirm):
            db.delete_user(user["id"])
            sign_out()
            st.rerun()
