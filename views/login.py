"""Sign in / create account with a mobile number and a 4-digit PIN."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from utils import db
from utils.session import L, auth_error_text, lang, sign_in
from utils.ui import esc

METRICS = Path(__file__).resolve().parent.parent / "reports" / "metrics.json"


@st.cache_data(show_spinner=False)
def headline_numbers() -> tuple[str, str, str]:
    """Real numbers for the brand panel, read from the evaluation report."""
    try:
        rep = json.loads(METRICS.read_text(encoding="utf-8"))
        final = rep["experiments"][rep["deployment"]["final_experiment"]]
        n_classes = len([c for c in rep["dataset"]["classes"] if c != "Not_a_leaf"])
        return f"{final['lab_test']['accuracy'] * 100:.1f}%", f"{final['lab_test']['n']:,}", str(n_classes)
    except (OSError, KeyError, ValueError):
        return "—", "—", "38"


acc, n_test, n_classes = headline_numbers()

left, gap, right = st.columns([1.15, 0.08, 1])
with left:
    st.markdown(f"""<div class="ks-auth">
<div style="display:flex;align-items:center;gap:.6rem;font-weight:700;font-size:1.1rem">🌱 KisanSathi AI</div>
<div class="u">کسان ساتھی</div>
<h1>{L("Your crop doctor<br>that speaks Urdu.", "آپ کا فصلوں کا ڈاکٹر<br>جو اردو بولتا ہے")}</h1>
<p>{esc(L("Photograph one leaf. Get the disease, how urgent it is and what to spray, read aloud in Urdu.",
          "ایک پتے کی تصویر لیں۔ بیماری، اس کی شدت اور اسپرے کا طریقہ اردو آواز میں سنیں۔"))}</p>
<div class="kp"><div><b>{acc}</b>{L(f"accuracy on {n_test} unseen test images", f"{n_test} نئی تصاویر پر درستگی")}</div>
<div><b>{n_classes}</b>{L("diseases & healthy leaves, 14 crops", "بیماریاں اور صحت مند پتے، ۱۴ فصلیں")}</div>
<div><b>🔊</b>{L("advice in Urdu and English voice", "اردو اور انگریزی آواز میں مشورہ")}</div></div>
<div style="margin-top:1.2rem;font-size:.75rem;color:#8FA89B">AI2002 Semester Project</div>
</div>""", unsafe_allow_html=True)

with right:
    choice = st.segmented_control("lang", ["en", "ur"], default=lang(), label_visibility="collapsed",
                                  format_func=lambda c: "English" if c == "en" else "اردو", key="login_lang")
    if choice and choice != lang():
        st.session_state.lang = choice
        st.rerun()

    st.markdown(f"## {L('Welcome', 'خوش آمدید')}")
    st.caption(L("Just your mobile number and a 4-digit PIN. No email or password needed.",
                 "صرف موبائل نمبر اور چار ہندسوں کا پن۔ ای میل یا پاس ورڈ کی ضرورت نہیں۔"))

    tab_in, tab_up = st.tabs([L("Sign in", "سائن ان"), L("Create account", "نیا اکاؤنٹ")])

    with tab_in:
        with st.form("sign_in", border=False):
            phone = st.text_input(L("Mobile number", "موبائل نمبر"), placeholder="03XX XXXXXXX")
            pin = st.text_input(L("4-digit PIN", "چار ہندسوں کا پن"), type="password", max_chars=4)
            if st.form_submit_button(L("Sign in  →", "سائن ان"), type="primary", width="stretch"):
                try:
                    sign_in(db.authenticate(phone, pin))
                    st.rerun()
                except db.AuthError as exc:
                    st.error(auth_error_text(str(exc)))

    with tab_up:
        with st.form("sign_up", border=False):
            name = st.text_input(L("Your name", "آپ کا نام"), max_chars=60)
            phone_new = st.text_input(L("Mobile number", "موبائل نمبر"), placeholder="03XX XXXXXXX", key="phone_new")
            c1, c2 = st.columns(2)
            pin1 = c1.text_input(L("Make a 4-digit PIN", "پن بنائیں"), type="password", max_chars=4)
            pin2 = c2.text_input(L("Repeat PIN", "پن دوبارہ"), type="password", max_chars=4)
            role = st.radio(L("I am a…", "میں ہوں…"), ["farmer", "expert"], horizontal=True,
                            format_func=lambda r: L("🌾 Farmer — simple, Urdu voice", "🌾 کسان") if r == "farmer"
                            else L("📊 Agri expert — adds exact AI scores", "📊 ماہرِ زراعت"))
            if st.form_submit_button(L("Create account  →", "اکاؤنٹ بنائیں"), type="primary", width="stretch"):
                if pin1 != pin2:
                    st.error(L("The two PINs do not match.", "دونوں پن ایک جیسے نہیں"))
                else:
                    try:
                        sign_in(db.create_user(phone_new, pin1, name, role, lang()))
                        st.rerun()
                    except db.AuthError as exc:
                        st.error(auth_error_text(str(exc)))

    st.markdown(f"<div style='text-align:center;color:#7A867F;font-size:.8rem;margin:.4rem 0'>{L('or', 'یا')}</div>",
                unsafe_allow_html=True)
    if st.button(L("Try the demo without an account", "اکاؤنٹ کے بغیر آزمائیں"), width="stretch"):
        sign_in(db.create_guest(lang()))
        st.rerun()
    st.caption(L("🔒 Your PIN is stored only as a salted hash. Your scans are private to your account.",
                 "🔒 آپ کا پن محفوظ طریقے سے رکھا جاتا ہے۔ آپ کے معائنے صرف آپ دیکھ سکتے ہیں۔"))
