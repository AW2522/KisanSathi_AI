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
[data-testid="stSidebar"] {{ background: {BRAND_DARK}; border-right: 0; }}
[data-testid="stSidebar"] * {{ color: #DCE7E0; }}
[data-testid="stSidebarNav"] a {{ border-radius: 12px; padding: .45rem .7rem; margin: 2px 0; }}
[data-testid="stSidebarNav"] a:hover {{ background: rgba(255,255,255,.07); }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background: rgba(201,162,39,.18); box-shadow: inset 3px 0 0 {ACCENT}; }}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{ color: #FFFFFF; font-weight: 700; }}
[data-testid="stSidebarNavSeparator"] {{ border-color: #245A47; }}
[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {{ color: #86A194; }}
[data-testid="stSidebar"] .stButton>button {{ background: {ACCENT}; color: {BRAND_DARK}; border: 0; }}
[data-testid="stSidebar"] .stButton>button * {{ color: {BRAND_DARK}; }}
.ks-brand {{ display:flex; align-items:center; gap:.7rem; padding:.2rem 0 .6rem 0; }}
.ks-brand .mark {{ width:42px; height:42px; border-radius:12px; background:{BRAND}; display:flex; align-items:center; justify-content:center; font-size:1.4rem; }}
.ks-brand b {{ display:block; font-size:1.1rem; color:#fff; }}
.ks-brand .u {{ font-family:'Noto Nastaliq Urdu',serif; color:{ACCENT}; font-size:.85rem; line-height:1.7; }}
.ks-help {{ background:#16402F; border:1px solid #245A47; border-radius:14px; padding:.8rem .9rem; margin-top:1rem; }}
.ks-help b {{ color:#fff; }} .ks-help div {{ font-size:.8rem; color:#B9CBC1; }}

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

/* ---- dashboard components ---- */
.ks-greet h1 {{ font-size:1.75rem; margin:0; padding:0; letter-spacing:-.4px; }}
.ks-greet p {{ margin:.15rem 0 0 0; color:#4F5D55; }}
.ks-stat {{ background:#fff; border:1px solid #E1E7E2; border-radius:16px; padding:.9rem 1rem; display:flex; gap:.8rem; align-items:center; height:100%; }}
.ks-stat .ic {{ width:44px; height:44px; border-radius:13px; background:#EEF3EF; display:flex; align-items:center; justify-content:center; font-size:1.3rem; flex:none; }}
.ks-stat .l {{ font-size:.8rem; color:#4F5D55; font-weight:600; }}
.ks-stat .v {{ font-size:1.8rem; font-weight:700; line-height:1.15; color:#16231D; }}
.ks-stat .s {{ font-size:.75rem; color:#5F6B63; }}
.ks-stat.alert {{ background:#FDF1EF; border-color:#F2C9C3; }}
.ks-stat.alert .l, .ks-stat.alert .v {{ color:#8C1D16; }}
.ks-stat.alert .ic {{ background:#FBE3DF; }}
.ks-scan {{ background:{BRAND_DARK}; color:#fff; border-radius:20px; padding:1.4rem 1.5rem; position:relative; overflow:hidden; }}
.ks-scan .k {{ color:{ACCENT}; font-size:.78rem; font-weight:700; letter-spacing:.5px; text-transform:uppercase; }}
.ks-scan h2 {{ color:#fff; font-size:1.5rem; margin:.3rem 0 0 0; padding:0; letter-spacing:-.3px; }}
.ks-scan .u {{ font-family:'Noto Nastaliq Urdu',serif; direction:rtl; text-align:left; color:#D7E3DC; font-size:1.05rem; line-height:2; }}
.ks-steps3 {{ display:flex; align-items:center; gap:.6rem; background:rgba(255,255,255,.06); border:1px solid #245A47; border-radius:14px; padding:.7rem .9rem; margin-top:.7rem; }}
.ks-steps3 .st {{ display:flex; align-items:center; gap:.55rem; flex:1; min-width:0; }}
.ks-steps3 .n {{ width:30px; height:30px; border-radius:50%; background:{ACCENT}; color:{BRAND_DARK}; font-weight:700; display:flex; align-items:center; justify-content:center; flex:none; }}
.ks-steps3 b {{ display:block; font-size:.9rem; color:#fff; white-space:nowrap; }}
.ks-steps3 small {{ display:block; color:#B9CBC1; font-size:.75rem; }}
.ks-steps3 .ar {{ color:#4F8A74; }}
.ks-stepper {{ display:flex; align-items:center; background:#fff; border:1px solid #E1E7E2; border-radius:16px; padding:.8rem 1.2rem; margin-bottom:1rem; }}
.ks-stepper .st {{ display:flex; align-items:center; gap:.6rem; flex:none; }}
.ks-stepper .n {{ width:34px; height:34px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:700; flex:none; background:#E3ECE6; color:#5F6B63; }}
.ks-stepper .done .n {{ background:{BRAND}; color:#fff; }}
.ks-stepper .now .n {{ background:{ACCENT}; color:{BRAND_DARK}; box-shadow:0 0 0 5px #F5EBC8; }}
.ks-stepper b {{ display:block; font-size:.9rem; }}
.ks-stepper small {{ display:block; color:#5F6B63; font-size:.75rem; }}
.ks-stepper .ln {{ flex:1; height:3px; border-radius:2px; background:#E1E7E2; margin:0 .9rem; }}
.ks-stepper .ln.done {{ background:{BRAND}; }}
.ks-pill {{ display:inline-flex; align-items:center; gap:.3rem; font-size:.78rem; font-weight:700; padding:.2rem .65rem; border-radius:999px; white-space:nowrap; }}
.ks-banner {{ border-radius:16px 16px 0 0; padding:.9rem 1.2rem; color:#fff; display:flex; gap:.8rem; align-items:center; }}
.ks-banner .i {{ font-size:1.6rem; }}
.ks-banner b {{ font-size:1.2rem; display:block; }}
.ks-banner .u {{ font-family:'Noto Nastaliq Urdu',serif; line-height:1.9; }}
.ks-legend {{ display:flex; gap:.9rem; flex-wrap:wrap; font-size:.75rem; color:#3B4740; padding:.5rem 1.2rem; background:#FAFBF9; border:1px solid #E1E7E2; border-top:0; }}
.ks-legend span {{ opacity:.55; }} .ks-legend span.on {{ opacity:1; font-weight:700; }}
.ks-resbody {{ background:#fff; border:1px solid #E1E7E2; border-top:0; border-radius:0 0 16px 16px; padding:1rem 1.2rem 1.1rem; margin-bottom:1rem; }}
.ks-sure {{ background:#F7F8F5; border-radius:12px; padding:.7rem .9rem; margin-top:.8rem; }}
.ks-sure .row {{ display:flex; justify-content:space-between; font-size:.85rem; color:#3B4740; }}
.ks-sure .bars {{ display:grid; grid-template-columns:repeat(3,1fr); gap:4px; margin-top:.45rem; }}
.ks-sure .bars div {{ height:8px; border-radius:4px; background:#E1E7E2; }}
.ks-sure .lbl {{ display:grid; grid-template-columns:repeat(3,1fr); font-size:.7rem; color:#5F6B63; margin-top:.2rem; }}
.ks-sure .x {{ font-size:.72rem; color:#5F6B63; margin-top:.35rem; }}
.ks-dots {{ display:inline-flex; gap:3px; vertical-align:middle; }} .ks-dots i {{ width:14px; height:6px; border-radius:3px; background:#E1E7E2; display:inline-block; }}
.ks-task {{ display:flex; gap:.7rem; align-items:center; padding:.55rem 0; border-top:1px solid #EDF0EC; }}
.ks-task .ic {{ width:38px; height:38px; border-radius:11px; display:flex; align-items:center; justify-content:center; flex:none; font-size:1.05rem; }}
.ks-task b {{ display:block; font-size:.9rem; }} .ks-task small {{ display:block; font-size:.78rem; font-weight:600; }}
.ks-row {{ display:flex; gap:.8rem; align-items:center; padding:.55rem 0; border-top:1px solid #EDF0EC; }}
.ks-row img, .ks-thumbph {{ width:46px; height:46px; border-radius:11px; object-fit:cover; flex:none; background:#E3ECE6; }}
.ks-row .main {{ flex:1; min-width:0; }} .ks-row .main b {{ display:block; font-size:.92rem; }}
.ks-row .main small {{ color:#5F6B63; font-size:.78rem; }}
.ks-row .meta {{ width:110px; font-size:.78rem; color:#3B4740; }}
.ks-lib {{ background:#fff; border:1px solid #E1E7E2; border-radius:16px; overflow:hidden; margin-bottom:.4rem; }}
.ks-lib img {{ width:100%; height:150px; object-fit:cover; display:block; }}
.ks-lib .b {{ padding:.7rem .85rem .2rem; }}
.ks-lib .c {{ font-size:.75rem; color:#5F6B63; font-weight:600; }}
.ks-lib .n {{ font-weight:700; font-size:1rem; }}
.ks-lib .u {{ font-family:'Noto Nastaliq Urdu',serif; direction:rtl; text-align:left; color:{BRAND}; line-height:1.9; font-size:.9rem; }}
.ks-lib .d {{ font-size:.8rem; color:#3B4740; min-height:2.6em; }}
.ks-guide {{ display:grid; grid-template-columns:repeat(3,1fr); gap:.6rem; }}
.ks-guide div {{ text-align:center; font-size:.75rem; }}
.ks-guide .ph {{ height:70px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-size:1.8rem; border:2px solid; margin-bottom:.25rem; }}
.ks-trend {{ display:flex; gap:.7rem; align-items:center; background:#fff; border:1px solid #E1E7E2; border-radius:14px; padding:.7rem .9rem; margin-bottom:1rem; }}
.ks-auth {{ background:{BRAND_DARK}; color:#fff; border-radius:22px; padding:2rem 2.1rem; min-height:560px; display:flex; flex-direction:column; position:relative; overflow:hidden; }}
.ks-auth .u {{ font-family:'Noto Nastaliq Urdu',serif; color:{ACCENT}; font-size:3rem; line-height:1.8; margin-top:auto; }}
.ks-auth h1 {{ color:#fff; font-size:2.1rem; line-height:1.15; margin:0; padding:0; letter-spacing:-.6px; }}
.ks-auth p {{ color:#B9CBC1; font-size:1rem; }}
.ks-auth .kp {{ display:grid; grid-template-columns:repeat(3,1fr); gap:.6rem; margin-top:1rem; }}
.ks-auth .kp div {{ border:1px solid #2C6553; border-radius:12px; padding:.7rem; font-size:.72rem; color:#B9CBC1; }}
.ks-auth .kp b {{ display:block; color:#fff; font-size:1.3rem; }}
.ks-note {{ background:#FFF8E1; border:1px solid #EBD58A; border-radius:12px; padding:.6rem .9rem; font-size:.85rem; color:#5B4A0E; margin-bottom:1rem; }}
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


# ---------------------------------------------------------------- dashboard / farmer components
def level_pill(level: str, lang: str = "en") -> str:
    from utils.farm import LEVELS
    col, tint, icon, en, ur, *_ = LEVELS[level]
    return f'<span class="ks-pill" style="background:{tint};color:{col}">{icon} {esc(ur if lang == "ur" else en)}</span>'


def stat_card(icon: str, label: str, value, sub: str = "", alert: bool = False) -> str:
    return (f'<div class="ks-stat{" alert" if alert else ""}"><div class="ic">{icon}</div><div>'
            f'<div class="l">{esc(label)}</div><div class="v">{esc(value)}</div><div class="s">{esc(sub)}</div></div></div>')


def sure_dots(key: str) -> str:
    from utils.farm import SURENESS
    n = SURENESS[key][0]
    color = {"very": BRAND, "fairly": "#9A6400", "not": "#5F6B63"}[key]
    return '<span class="ks-dots">' + "".join(
        f'<i style="background:{color if i < n else "#E1E7E2"}"></i>' for i in range(3)) + "</span>"


def thumb_uri(data: bytes | None) -> str | None:
    import base64
    return f"data:image/jpeg;base64,{base64.b64encode(data).decode()}" if data else None


def thumb_img(data: bytes | None) -> str:
    uri = thumb_uri(data)
    return f'<img src="{uri}" alt="">' if uri else '<span class="ks-thumbph"></span>'


def stepper(steps: list[tuple[str, str]], current: int) -> str:
    """steps: [(title, subtitle)], current: 0-based index of the active step (len(steps) = all done)."""
    parts = []
    for i, (title, sub) in enumerate(steps):
        state = "done" if i < current else "now" if i == current else ""
        mark = "✓" if i < current else str(i + 1)
        parts.append(f'<div class="st {state}"><span class="n">{mark}</span><span><b>{esc(title)}</b>'
                     f'<small>{esc(sub)}</small></span></div>')
        if i < len(steps) - 1:
            parts.append(f'<div class="ln {"done" if i < current else ""}"></div>')
    return f'<div class="ks-stepper">{"".join(parts)}</div>'
