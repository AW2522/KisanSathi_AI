"""
KisanSathi AI - Streamlit entry point.

Run with:  streamlit run app.py

Signed out  -> phone + PIN sign-in / sign-up (views/login.py)
Signed in   -> dark sidebar navigation + top bar (search, date, language, notification bell, account)
               Home · Scan a Leaf · My Scans · Disease Library · Settings, and for evaluation:
               AI Model (metrics) · How It Works
"""

from datetime import datetime

import streamlit as st

from utils import db, farm
from utils.disease_detector import is_model_available, load_model
from utils.session import PAGES, L, current_user, is_expert, lang, seen_at, sign_out
from utils.tts_engine import synthesize
from utils.ui import esc, inject_css

st.set_page_config(page_title="KisanSathi AI — Crop Disease Diagnosis", page_icon="🌾",
                   layout="wide", initial_sidebar_state="expanded")
inject_css()

st.session_state.setdefault("lang", "en")
st.session_state.setdefault("autoplay", True)
st.session_state.setdefault("show_gradcam", True)

user = current_user()

# ---------------------------------------------------------------- signed out: only the sign-in page
if user is None:
    st.markdown('<style>[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none}</style>',
                unsafe_allow_html=True)
    st.navigation([st.Page("views/login.py", title="Sign in", icon="🔐")], position="hidden").run()
    st.stop()

# ---------------------------------------------------------------- signed in
if is_model_available():
    load_model()   # cached for the process, so the first scan is fast

pages = {
    "": [
        st.Page(PAGES["home"], title=L("Home", "ہوم"), icon="🏠", default=True),
        st.Page(PAGES["scan"], title=L("Scan a Leaf", "پتا چیک کریں"), icon="📷"),
        st.Page(PAGES["scans"], title=L("My Scans", "میرے معائنے"), icon="🗂️"),
        st.Page(PAGES["library"], title=L("Disease Library", "بیماریوں کی معلومات"), icon="📚"),
    ],
    L("Expert view", "ماہر کے لیے"): [
        st.Page(PAGES["model"], title=L("AI Model", "اے آئی ماڈل"), icon="📊"),
        st.Page(PAGES["about"], title=L("How It Works", "یہ کیسے کام کرتا ہے"), icon="🧠"),
    ],
    L("Account", "اکاؤنٹ"): [
        st.Page(PAGES["settings"], title=L("Settings", "ترتیبات"), icon="⚙️"),
    ],
}

GUIDE = {
    "en": ("Welcome to KisanSathi. To check a crop, open Scan a Leaf and take a close photo of one leaf in daylight. "
           "The app tells you the disease, how urgent it is, and what to spray, and reads the advice aloud. "
           "Green means healthy, yellow means watch and check again in a week, red means act within two days. "
           "The bell at the top reminds you when it is time to spray again."),
    "ur": ("کسان ساتھی میں خوش آمدید۔ فصل چیک کرنے کے لیے پتا چیک کریں کھولیں اور دن کی روشنی میں ایک پتے کی قریب سے تصویر لیں۔ "
           "ایپ بیماری، اس کی شدت اور اسپرے کا طریقہ بتاتی ہے اور مشورہ آواز میں سناتی ہے۔ "
           "سبز کا مطلب صحت مند، پیلا یعنی نظر رکھیں اور ایک ہفتے بعد دوبارہ دیکھیں، سرخ یعنی دو دن کے اندر علاج کریں۔ "
           "اوپر گھنٹی آپ کو دوبارہ اسپرے کا وقت یاد دلاتی ہے۔"),
}

st.logo("assets/logo.svg", size="large")
nav = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.markdown(f'<div class="ks-help"><b>{L("Need help?", "مدد چاہیے؟")}</b>'
                f'<div>{L("Hear how to use the app in Urdu or English.", "ایپ استعمال کرنے کا طریقہ سنیں")}</div></div>',
                unsafe_allow_html=True)
    if st.button(f"🔊 {L('Listen to guide', 'رہنمائی سنیں')}", width="stretch"):
        st.session_state.play_guide = True
    if st.session_state.get("play_guide"):
        with st.spinner("…"):
            audio = synthesize(GUIDE[lang()], lang())
        if audio:
            st.audio(str(audio), format="audio/mp3", autoplay=True)
        else:
            st.caption(GUIDE[lang()])
    if not is_model_available():
        st.error(L("Model file missing — run ml/train.py", "ماڈل فائل موجود نہیں"))

# ---------------------------------------------------------------- top bar
scans = db.list_scans(user["id"])
notes, unread = farm.notifications(scans, seen_at(user))
scan_by_id = {s["id"]: s for s in scans}

bar = st.columns([4.2, 1.7, 1.5, 0.9, 1.7], vertical_alignment="center")
with bar[0]:
    query = st.text_input("search", placeholder=L("🔍  Search a disease or crop…", "🔍  بیماری یا فصل تلاش کریں…"),
                          label_visibility="collapsed", key="top_search")
    if query and query != st.session_state.get("_handled_search"):
        st.session_state._handled_search = query
        st.session_state.library_query = query
        st.switch_page(PAGES["library"])
with bar[1]:
    st.markdown(f'<div style="color:#3B4740;font-size:.9rem">📅 {datetime.now():%a, %d %b %Y}</div>',
                unsafe_allow_html=True)
with bar[2]:
    choice = st.segmented_control("lang", ["en", "ur"], default=lang(), label_visibility="collapsed",
                                  format_func=lambda c: "EN" if c == "en" else "اردو", key="lang_toggle")
    if choice and choice != lang():
        st.session_state.lang = choice
        db.update_user(user["id"], lang=choice)
        st.rerun()
with bar[3]:
    with st.popover(f"🔔 {unread}" if unread else "🔔", width="stretch"):
        head = st.columns([3, 2], vertical_alignment="center")
        head[0].markdown(f"**{L('Notifications', 'اطلاعات')}**")
        if head[1].button(L("Mark all read", "سب پڑھ لیے"), key="nt_seen", disabled=not unread):
            db.mark_notifications_seen(user["id"])
            st.rerun()
        if not notes:
            st.caption(L("Nothing yet. Reminders appear here after your scans.",
                         "ابھی کچھ نہیں۔ معائنے کے بعد یاد دہانیاں یہاں آئیں گی۔"))
        for i, n in enumerate(notes):
            icon = {"act": "🔴", "watch": "🟡", "retake": "📷", "ok": "🟢"}.get(n.level, "📊")
            is_new = n.kind != "summary" and (seen_at(user) is None or n.created > seen_at(user))
            st.markdown(f"{icon} **{esc(n.title(lang()))}**{' 🆕' if is_new else ''}  \n"
                        f"<span style='font-size:.85rem;color:#4F5D55'>{esc(n.detail(lang()))}</span>",
                        unsafe_allow_html=True)
            if n.scan_id is not None:
                b = st.columns(2)
                if b[0].button(L("Retake" if n.kind == "retake" else "Re-scan", "دوبارہ تصویر"), key=f"nt_go_{i}"):
                    st.session_state.scan_field = scan_by_id[n.scan_id]["field"]
                    st.switch_page(PAGES["scan"])
                if b[1].button(L("Dismiss" if n.kind == "retake" else "Done", "ہو گیا"), key=f"nt_done_{i}"):
                    db.complete_reminder(user["id"], n.scan_id)
                    st.rerun()
            st.divider()
        st.caption(L("🛡 Made from your own scans. Nothing is sent to anyone else.",
                     "🛡 یہ آپ کے اپنے معائنوں سے بنی ہیں"))
with bar[4]:
    role = L("Agri expert", "ماہرِ زراعت") if is_expert(user) else L("Farmer", "کسان")
    with st.popover(f"👤 {user['name']}", width="stretch"):
        st.markdown(f"**{esc(user['name'])}**  \n{role}")
        if not user["phone"].startswith("guest-"):
            st.caption(f"+{user['phone'][:2]} {user['phone'][2:5]} ••• {user['phone'][-3:]}")
        else:
            st.caption(L("Demo account — data is not kept after sign-out.", "ڈیمو اکاؤنٹ"))
        st.page_link(PAGES["settings"], label=L("Settings", "ترتیبات"), icon="⚙️")
        if st.button(L("Sign out", "سائن آؤٹ"), key="sign_out", width="stretch"):
            if user["phone"].startswith("guest-"):
                db.delete_user(user["id"])
            sign_out()
            st.rerun()

st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)
nav.run()
