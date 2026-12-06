"""My Scans: the signed-in user's full history with photos, filters, export and delete."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import db, farm
from utils.session import PAGES, L, current_user, is_expert, lang
from utils.ui import thumb_uri

user = current_user()
LANG = lang()
scans = db.list_scans(user["id"])

st.markdown(f'<div class="ks-greet"><h1>{L("My scans", "میرے معائنے")}</h1>'
            f'<p>{L("Every leaf you have checked, saved to your account.", "آپ کے تمام معائنے، آپ کے اکاؤنٹ میں محفوظ")}</p></div>',
            unsafe_allow_html=True)
st.write("")

if not scans:
    st.info(L("No scans yet. Check your first leaf to start your history.", "ابھی کوئی معائنہ نہیں۔"))
    st.page_link(PAGES["scan"], label=L("Scan a leaf", "پتا چیک کریں"), icon="📷")
    st.stop()

level_names = {k: farm.level_text(k, LANG)[0] for k in farm.LEVELS}
f1, f2, f3 = st.columns([2, 2, 1.2], vertical_alignment="bottom")
chosen_levels = f1.multiselect(L("Status", "حالت"), list(farm.LEVELS), default=list(farm.LEVELS),
                               format_func=level_names.get)
all_fields = sorted({s["field"] for s in scans})
chosen_fields = f2.multiselect(L("Field", "کھیت"), all_fields, default=all_fields)
rows = [s for s in scans if s["level"] in chosen_levels and s["field"] in chosen_fields]

feedback_names = {"yes": L("👍 Correct", "👍 درست"), "no": L("👎 Wrong", "👎 غلط"), "unsure": L("Not sure", "معلوم نہیں"),
                  None: ""}
table = pd.DataFrame([{
    "id": s["id"],
    L("Photo", "تصویر"): thumb_uri(s["thumb"]),
    L("When", "کب"): s["created_at"],
    L("Field", "کھیت"): s["field"],
    L("Result", "نتیجہ"): farm.scan_title(s["label"], s["status"], LANG),
    L("Status", "حالت"): f"{farm.LEVELS[s['level']][2]} {level_names[s['level']]}",
    L("How sure", "یقین"): farm.sureness_text(farm.sureness(s["confidence"], s["status"]), LANG),
    **({L("Confidence %", "اعتماد %"): round(s["confidence"] * 100, 1)} if is_expert(user) else {}),
    L("Your feedback", "آپ کی رائے"): feedback_names[s["feedback"]],
    L("Reminder", "یاد دہانی"): (s["remind_at"].strftime("%d %b") + (" ✓" if s["reminder_done"] else ""))
    if s["remind_at"] else "",
} for s in rows])

f3.download_button(L("⬇ Download CSV", "⬇ ڈاؤن لوڈ"), table.drop(columns=[L("Photo", "تصویر")]).to_csv(index=False),
                   file_name="kisansathi_scans.csv", mime="text/csv", width="stretch")

st.caption(L(f"{len(rows)} of {len(scans)} scans · select rows to delete them",
             f"{len(scans)} میں سے {len(rows)} معائنے"))
event = st.dataframe(
    table, hide_index=True, width="stretch", height=min(80 + 62 * len(table), 640), row_height=58,
    column_order=[c for c in table.columns if c != "id"], on_select="rerun", selection_mode="multi-row",
    column_config={
        L("Photo", "تصویر"): st.column_config.ImageColumn(width="small"),
        L("When", "کب"): st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm"),
        L("Confidence %", "اعتماد %"): st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
    })

selected = [int(table.iloc[i]["id"]) for i in event.selection.rows]
if selected:
    if st.button(L(f"🗑 Delete {len(selected)} selected scan{'s' if len(selected) > 1 else ''}",
                   f"🗑 {len(selected)} معائنے حذف کریں"), type="primary"):
        for scan_id in selected:
            db.delete_scan(user["id"], scan_id)
        st.rerun()

wrong = sum(s["feedback"] == "no" for s in scans)
rated = sum(s["feedback"] in ("yes", "no") for s in scans)
if rated:
    st.caption(L(f"Your feedback: the AI was right in {rated - wrong} of {rated} scans you rated.",
                 f"آپ کی رائے کے مطابق {rated} میں سے {rated - wrong} نتائج درست تھے۔"))
