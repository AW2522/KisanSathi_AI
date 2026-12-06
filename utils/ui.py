"""Shared Streamlit look & feel: theme CSS, header and small HTML components."""

from __future__ import annotations

import html

import streamlit as st

BRAND = "#1B4D3E"
BRAND_DARK = "#0F2E25"
ACCENT = "#C9A227"
SERIES = {"lab_test": "#257de0", "field_test": "#f47230"}   # categorical slots 1 & 2 (validated palette)
SERIES_LABEL = {"lab_test": "Lab test (PlantVillage + non-leaf)", "field_test": "Field test (PlantDoc)"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600;700&family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText {{ font-family: 'Inter', system-ui, sans-serif; }}
.stApp {{ background: #F5F7F4; }}
.block-container {{ padding-top: 3.2rem; max-width: 1240px; }}
[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid #E5E9E4; }}

.ks-hero {{ background: linear-gradient(120deg, {BRAND} 0%, {BRAND_DARK} 100%); color: #fff;
  border-radius: 18px; padding: 1.4rem 1.8rem; margin-bottom: 1.3rem; display:flex; align-items:center; gap:1.1rem;
  box-shadow: 0 8px 24px rgba(15,46,37,.18); }}
.ks-hero .logo {{ font-size: 2.4rem; line-height: 1; }}
.ks-hero h1 {{ color:#fff; font-size: 1.75rem; margin:0; padding:0; font-weight:700; letter-spacing:-.3px; }}
.ks-hero p {{ color:#E8D99A; margin:.2rem 0 0 0; font-size: 1rem; }}
.ks-hero .pill {{ margin-left:auto; background: rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.25);
  padding:.35rem .8rem; border-radius:999px; font-size:.8rem; color:#fff; white-space:nowrap; }}

.ks-card {{ background:#fff; border:1px solid #E5E9E4; border-radius:16px; padding:1.2rem 1.3rem; margin-bottom:1rem;
  box-shadow: 0 2px 10px rgba(0,0,0,.03); }}
.ks-step {{ font-weight:700; color:{BRAND}; font-size:1.05rem; margin-bottom:.6rem; }}
.ks-muted {{ color:#5F6B63; font-size:.9rem; }}

.ks-result-title {{ font-size:1.6rem; font-weight:700; color:#16231D; margin:.2rem 0 .1rem 0; line-height:1.25; }}
.ks-result-sub {{ color:#5F6B63; font-size:1rem; margin-bottom:.7rem; }}
.ks-chip {{ display:inline-block; padding:.22rem .7rem; border-radius:999px; font-size:.8rem; font-weight:600;
  background:#EEF3EF; color:{BRAND}; margin-right:.35rem; margin-bottom:.3rem; border:1px solid #DCE5DE; }}
.ks-badge {{ display:inline-flex; align-items:center; gap:.35rem; padding:.25rem .75rem; border-radius:999px;
  font-size:.8rem; font-weight:700; color:#fff; margin-right:.35rem; }}
.ks-ok {{ background:#E7F4EA; color:#1E6B34; border:1px solid #BFE1C8; }}
.ks-bad {{ background:#FDECEA; color:#A1281D; border:1px solid #F5C2BC; }}

.ks-conf {{ margin:.6rem 0 .2rem 0; }}
.ks-conf-row {{ display:flex; justify-content:space-between; font-size:.85rem; color:#3B4740; margin-bottom:.25rem; }}
.ks-bar {{ height:10px; background:#EDF0EC; border-radius:6px; overflow:hidden; position:relative; }}
.ks-bar > span {{ display:block; height:100%; border-radius:6px; background:{BRAND}; }}
.ks-bar .thr {{ position:absolute; top:-3px; bottom:-3px; width:2px; background:#16231D; opacity:.55; }}

.ks-alt {{ display:grid; grid-template-columns: 1fr 64px; gap:.15rem .6rem; align-items:center; margin:.35rem 0; font-size:.88rem; }}
.ks-alt .ks-bar {{ height:7px; grid-column: 1 / 3; }}
.ks-alt .ks-bar > span {{ background:#7FA08E; }}

.ks-urdu {{ font-family:'Noto Nastaliq Urdu', serif; direction:rtl; text-align:right; line-height:2.15; font-size:1.12rem; color:#16231D; }}
.ks-urdu-title {{ font-family:'Noto Nastaliq Urdu', serif; direction:rtl; text-align:right; font-size:1.45rem; font-weight:700; color:{BRAND}; line-height:2; }}
.ks-list {{ margin:0; padding-left:1.1rem; }}
.ks-list li {{ margin:.35rem 0; }}
.ks-list.rtl {{ direction:rtl; text-align:right; padding-right:1.3rem; padding-left:0; }}

.ks-alert {{ border-radius:14px; padding:1rem 1.2rem; margin:.4rem 0 1rem 0; }}
.ks-alert.warn {{ background:#FFF6E0; border:1px solid #F2D38A; }}
.ks-alert.err {{ background:#FDECEA; border:1px solid #F5C2BC; }}
.ks-alert h4 {{ margin:0 0 .3rem 0; font-size:1.05rem; }}

.ks-kpi {{ background:#fff; border:1px solid #E5E9E4; border-radius:14px; padding:1rem 1.1rem; height:100%; }}
.ks-kpi .v {{ font-size:1.8rem; font-weight:700; color:#16231D; line-height:1.1; }}
.ks-kpi .l {{ color:#5F6B63; font-size:.82rem; margin-top:.25rem; }}
.ks-kpi .d {{ color:#1E6B34; font-size:.8rem; margin-top:.25rem; font-weight:600; }}

.ks-empty {{ text-align:center; padding:2.2rem 1rem; color:#5F6B63; }}
.ks-empty .big {{ font-size:2.6rem; }}
.ks-steps {{ display:grid; grid-template-columns:repeat(3,1fr); gap:.7rem; margin-top:1.2rem; }}
.ks-steps div {{ background:#F5F7F4; border-radius:12px; padding:.8rem; font-size:.85rem; color:#3B4740; }}
.ks-steps b {{ display:block; font-size:1.3rem; margin-bottom:.2rem; }}

.stButton>button {{ border-radius:10px; font-weight:600; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; }}
footer {{ visibility:hidden; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text))


def hero(title: str, subtitle: str, pill: str | None = None) -> None:
    pill_html = f'<div class="pill">{esc(pill)}</div>' if pill else ""
    st.markdown(f'<div class="ks-hero"><div class="logo">🌾</div><div><h1>{esc(title)}</h1>'
                f'<p>{esc(subtitle)}</p></div>{pill_html}</div>', unsafe_allow_html=True)


def kpi(value: str, label: str, delta: str | None = None) -> str:
    d = f'<div class="d">{esc(delta)}</div>' if delta else ""
    return f'<div class="ks-kpi"><div class="v">{esc(value)}</div><div class="l">{esc(label)}</div>{d}</div>'


def bullet_list(items, rtl: bool = False) -> str:
    cls = "ks-list rtl ks-urdu" if rtl else "ks-list"
    return f'<ul class="{cls}">' + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>"


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"
