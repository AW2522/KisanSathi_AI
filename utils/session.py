"""Signed-in user and language for the current browser session."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from utils import db

PAGES = {
    "home": "views/home.py",
    "scan": "views/scan.py",
    "scans": "views/my_scans.py",
    "library": "views/library.py",
    "model": "views/performance.py",
    "about": "views/about.py",
    "settings": "views/settings.py",
}

AUTH_ERRORS = {
    "invalid_phone": ("Enter a Pakistani mobile number, e.g. 0300 1234567.", "درست موبائل نمبر لکھیں، مثلاً 0300 1234567"),
    "invalid_pin": ("The PIN must be exactly 4 digits.", "پن صرف چار ہندسوں کا ہونا چاہیے"),
    "invalid_name": ("Please enter your name (up to 60 letters).", "اپنا نام لکھیں"),
    "invalid_role": ("Choose Farmer or Agri expert.", "کسان یا ماہر منتخب کریں"),
    "phone_taken": ("An account with this number already exists. Please sign in.", "اس نمبر سے اکاؤنٹ پہلے سے موجود ہے، سائن ان کریں"),
    "wrong_credentials": ("Wrong mobile number or PIN.", "موبائل نمبر یا پن غلط ہے"),
    "locked": (f"Too many wrong PINs. Try again in {db.LOCK_MINUTES} minutes.", f"بہت زیادہ غلط کوششیں۔ {db.LOCK_MINUTES} منٹ بعد کوشش کریں"),
}


def lang() -> str:
    return st.session_state.get("lang", "en")


def L(en: str, ur: str) -> str:
    """Pick the string for the active language."""
    return ur if lang() == "ur" else en


def auth_error_text(code: str) -> str:
    en, ur = AUTH_ERRORS.get(code, (code, code))
    return L(en, ur)


def current_user() -> dict | None:
    uid = st.session_state.get("user_id")
    if uid is None:
        return None
    user = db.get_user(uid)
    if user is None:              # account deleted elsewhere
        sign_out()
    return user


def sign_in(user: dict) -> None:
    st.session_state.user_id = user["id"]
    st.session_state.lang = user["lang"]


def sign_out() -> None:
    for key in list(st.session_state.keys()):
        if key != "lang":
            del st.session_state[key]


def seen_at(user: dict) -> datetime | None:
    return datetime.fromisoformat(user["notif_seen_at"]) if user.get("notif_seen_at") else None


def is_expert(user: dict | None) -> bool:
    return bool(user) and user["role"] == "expert"
