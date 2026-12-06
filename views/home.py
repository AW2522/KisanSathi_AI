"""Home dashboard: everything on this page is computed from the signed-in user's saved scans."""

from __future__ import annotations

from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from utils import db, farm
from utils.session import PAGES, L, current_user, is_expert, lang
from utils.tts_engine import synthesize
from utils.ui import esc, level_pill, stat_card, sure_dots, thumb_img

user = current_user()
LANG = lang()
now = datetime.now()
scans = db.list_scans(user["id"])
summary = farm.stats(scans, now)
todo = farm.tasks(scans, now)

# ---------------------------------------------------------------- greeting
hour = now.hour
greet = L("Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening", "السلام علیکم")
if todo:
    status_line = L(f"You have <b style='color:#8C1D16'>{len(todo)} task{'s' if len(todo) != 1 else ''}</b> today.",
                    f"آج آپ کے <b style='color:#8C1D16'>{len(todo)} کام</b> ہیں۔")
elif scans:
    status_line = L("No tasks today. Your fields look under control.", "آج کوئی کام نہیں۔")
else:
    status_line = L("Start by scanning your first leaf.", "پہلے پتے کی تصویر سے شروع کریں۔")

g1, g2 = st.columns([4, 1.4], vertical_alignment="center")
g1.markdown(f'<div class="ks-greet"><h1>{greet}, {esc(user["name"])}</h1><p>{status_line}</p></div>',
            unsafe_allow_html=True)
if g2.button(f"🔊 {L('Listen to today’s summary', 'آج کا خلاصہ سنیں')}", width="stretch"):
    if LANG == "ur":
        text = (f"السلام علیکم {user['name']}۔ آپ نے اب تک {summary['total']} معائنے کیے۔ "
                f"آج آپ کے {len(todo)} کام ہیں۔ " + " ".join(t.title("ur") for t in todo[:3]))
    else:
        text = (f"Hello {user['name']}. You have made {summary['total']} scans so far. "
                f"You have {len(todo)} tasks today. " + ". ".join(t.title("en") for t in todo[:3]))
    audio = synthesize(text, LANG)
    if audio:
        g2.audio(str(audio), format="audio/mp3", autoplay=True)
    else:
        g2.caption(text)

# ---------------------------------------------------------------- stat cards
share = f"{summary['healthy_share'] * 100:.0f}% {L('of clear scans', 'صاف معائنوں کا')}" if summary["healthy_share"] is not None else "—"
cards = st.columns(4)
cards[0].markdown(stat_card("📷", L("Total scans", "کل معائنے"), summary["total"],
                            L(f"+{summary['this_week']} this week", f"اس ہفتے {summary['this_week']}")), unsafe_allow_html=True)
cards[1].markdown(stat_card("✅", L("Healthy leaves", "صحت مند پتے"), summary["healthy"], share), unsafe_allow_html=True)
cards[2].markdown(stat_card("🍂", L("Diseases found", "بیماریاں ملیں"), summary["diseased"],
                            L(f"{summary['distinct_diseases']} different diseases", f"{summary['distinct_diseases']} مختلف بیماریاں")),
                  unsafe_allow_html=True)
cards[3].markdown(stat_card("⚠️", L("Needs follow-up", "توجہ درکار"), summary["follow_up"],
                            L("Re-spray or re-check due", "دوبارہ اسپرے یا معائنہ"), alert=summary["follow_up"] > 0),
                  unsafe_allow_html=True)
st.write("")

# ---------------------------------------------------------------- scan card + tasks
left, right = st.columns([1.75, 1], gap="medium")
with left:
    st.markdown(f"""<div class="ks-scan">
<div class="k">{L("Check your crop", "اپنی فصل چیک کریں")}</div>
<h2>{L("Is my leaf sick? Find out in 3 steps.", "کیا میرا پتا بیمار ہے؟ تین قدم میں جانیں")}</h2>
<div class="u">پتے کی تصویر لیں، بیماری اور علاج جانیں</div>
<div class="ks-steps3">
<div class="st"><span class="n">1</span><span><b>{L("Take a photo", "تصویر لیں")}</b><small>{L("One leaf, daylight", "ایک پتا، دن کی روشنی")}</small></span></div><span class="ar">→</span>
<div class="st"><span class="n">2</span><span><b>{L("AI checks it", "اے آئی جانچ")}</b><small>{L("About 1 second", "تقریباً ایک سیکنڈ")}</small></span></div><span class="ar">→</span>
<div class="st"><span class="n">3</span><span><b>{L("Get treatment", "علاج سنیں")}</b><small>{L("Read or listen", "پڑھیں یا سنیں")}</small></span></div>
</div></div>""", unsafe_allow_html=True)
    b = st.columns(3)
    for col, mode, text, kind in [(b[0], "camera", f"📷 {L('Take photo', 'تصویر لیں')}", "primary"),
                                  (b[1], "upload", f"📁 {L('Upload photo', 'تصویر اپ لوڈ')}", "secondary"),
                                  (b[2], "samples", f"🧪 {L('Try a sample', 'نمونہ آزمائیں')}", "secondary")]:
        if col.button(text, key=f"go_{mode}", type=kind, width="stretch"):
            st.session_state.scan_mode = mode
            st.switch_page(PAGES["scan"])

with right:
    with st.container(border=True):
        n_txt = L(f"{len(todo)} to do", f"{len(todo)} باقی") if todo else L("All done", "سب مکمل")
        st.markdown(f"**{L('Today’s tasks', 'آج کے کام')}** &nbsp; "
                    f"<span class='ks-pill' style='background:{'#FDECEA' if todo else '#E7F4EA'};color:{'#8C1D16' if todo else '#1E6B34'}'>{n_txt}</span>",
                    unsafe_allow_html=True)
        if not todo:
            st.caption(L("Reminders to re-spray or re-check appear here automatically after you scan a sick leaf.",
                         "بیمار پتے کے معائنے کے بعد یاد دہانیاں یہاں خود آ جائیں گی۔"))
        for t in todo[:4]:
            col, tint, icon, *_ = farm.LEVELS[t.level]
            icon = {"spray": "🧴", "recheck": "🔁", "retake": "📷"}[t.kind]
            c = st.columns([5, 1], vertical_alignment="center")
            c[0].markdown(f'<div class="ks-task"><span class="ic" style="background:{tint}">{icon}</span><div>'
                          f'<b>{esc(t.title(LANG))}</b><small style="color:{col}">{esc(t.detail(LANG))}</small></div></div>',
                          unsafe_allow_html=True)
            if c[1].button("✓", key=f"task_done_{t.scan_id}", help=L("Mark as done", "مکمل")):
                db.complete_reminder(user["id"], t.scan_id)
                st.rerun()
        st.caption(L("Made automatically from your scans.", "آپ کے معائنوں سے خود بخود بنے"))

st.write("")

# ---------------------------------------------------------------- recent scans + crop health
left, right = st.columns([1.75, 1], gap="medium")
with left:
    with st.container(border=True):
        h = st.columns([3, 1], vertical_alignment="center")
        h[0].markdown(f"**{L('Recent scans', 'حالیہ معائنے')}**")
        h[1].page_link(PAGES["scans"], label=L("See all", "سب دیکھیں"))
        if not scans:
            st.caption(L("No scans yet.", "ابھی کوئی معائنہ نہیں"))
        rows = []
        for s in scans[:5]:
            sure = farm.sureness(s["confidence"], s["status"])
            exact = f" · {s['confidence'] * 100:.0f}%" if is_expert(user) else ""
            rows.append(f'<div class="ks-row">{thumb_img(s["thumb"])}<div class="main">'
                        f'<b>{esc(farm.scan_title(s["label"], s["status"], LANG))}</b>'
                        f'<small>{esc(s["field"])} · {s["created_at"]:%d %b, %H:%M}</small></div>'
                        f'<div class="meta">{sure_dots(sure)}<br>{esc(farm.sureness_text(sure, LANG))}{exact}</div>'
                        f'<div>{level_pill(s["level"], LANG)}</div></div>')
        st.markdown("".join(rows), unsafe_allow_html=True)

with right:
    with st.container(border=True):
        st.markdown(f"**{L('Crop health overview', 'فصل کی صحت')}**")
        counts = summary["levels"]
        order = [("ok", L("Healthy", "صحت مند"), "#1E6B34"), ("watch", L("Watch", "نظر رکھیں"), "#C98A14"),
                 ("act", L("Act now", "فوری علاج"), "#B3261E"), ("retake", L("Retake", "دوبارہ تصویر"), "#9AA59E")]
        donut = pd.DataFrame([{"level": name, "scans": counts.get(k, 0), "color": c, "order": i}
                              for i, (k, name, c) in enumerate(order) if counts.get(k, 0)])
        if donut.empty:
            st.caption(L("Your crop health chart appears after the first scan.", "پہلے معائنے کے بعد چارٹ نظر آئے گا"))
        else:
            total = int(donut["scans"].sum())
            donut["share"] = donut["scans"] / total
            base = alt.Chart(donut).encode(
                theta=alt.Theta("scans:Q", stack=True), order="order:Q",
                color=alt.Color("level:N", scale=alt.Scale(domain=list(donut["level"]), range=list(donut["color"])),
                                legend=alt.Legend(orient="right", title=None, labelFontSize=12)),
                tooltip=[alt.Tooltip("level:N", title=L("Status", "حالت")), alt.Tooltip("scans:Q", title=L("Scans", "معائنے")),
                         alt.Tooltip("share:Q", format=".0%", title=L("Share", "حصہ"))])
            ring = base.mark_arc(innerRadius=48, outerRadius=72, stroke="#fff", strokeWidth=2)
            center = alt.Chart(pd.DataFrame({"t": [str(total)]})).mark_text(fontSize=24, fontWeight="bold", color="#16231D") \
                .encode(text="t:N")
            st.altair_chart((ring + center).properties(height=170), width="stretch")

        days = farm.daily_counts(scans, 7, now)
        bars = pd.DataFrame({"day": [d.strftime("%a") for d, _ in days], "date": [d.strftime("%d %b") for d, _ in days],
                             "scans": [n for _, n in days], "i": range(7)})
        st.caption(L("Scans in the last 7 days", "پچھلے ۷ دن کے معائنے"))
        chart = alt.Chart(bars).mark_bar(color="#1B4D3E", cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=18).encode(
            x=alt.X("day:N", sort=alt.SortField("i"), title=None, axis=alt.Axis(labelAngle=0, ticks=False, domain=False)),
            y=alt.Y("scans:Q", title=None, scale=alt.Scale(domain=[0, max(2, int(bars["scans"].max()))]),
                  axis=alt.Axis(values=list(range(0, max(2, int(bars["scans"].max())) + 1)), format="d", grid=True,
                                gridColor="#EEF1EE", domain=False)),
            tooltip=[alt.Tooltip("date:N", title=L("Day", "دن")), alt.Tooltip("scans:Q", title=L("Scans", "معائنے"))])
        st.altair_chart(chart.properties(height=150).configure_view(stroke=None), width="stretch")
