"""
Farmer-facing logic, independent of Streamlit (so it is unit-testable):

* traffic-light level of a diagnosis (healthy / watch / act now / retake)
* "how sure is the AI" in plain words instead of a percentage
* tasks and notifications derived from the user's own saved scans
* dashboard statistics and before/after trend of a field
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta

from utils.knowledge import get_info

# ---------------------------------------------------------------- traffic light
LEVELS = {
    #          colour      tint        icon  English       Urdu           what to do (en / ur)
    "ok":     ("#1E6B34", "#E7F4EA", "✅", "Healthy",     "صحت مند",     "No action needed", "کسی کارروائی کی ضرورت نہیں"),
    "watch":  ("#9A6400", "#FFF3D6", "👁", "Watch",       "نظر رکھیں",   "Treat and check again in a week", "علاج کریں اور ایک ہفتے بعد دوبارہ دیکھیں"),
    "act":    ("#B3261E", "#FDECEA", "⚠️", "Act now",     "فوری علاج",   "Spray within 2 days", "دو دن کے اندر اسپرے کریں"),
    "retake": ("#5F6B63", "#EEF1EE", "📷", "Retake photo", "دوبارہ تصویر", "The AI is not sure. Take a clearer photo", "اے آئی کو یقین نہیں، صاف تصویر لیں"),
}
LEVEL_RANK = {"ok": 0, "watch": 1, "act": 2}
SEVERITY_TO_LEVEL = {"None": "ok", "Low": "watch", "Medium": "watch", "High": "act", "Critical": "act"}
REMIND_DAYS = {"act": 7, "watch": 7}          # re-spray / re-check interval
DUE_SOON = timedelta(days=2)                  # reminders show up as tasks this long before they are due
RETAKE_WINDOW = timedelta(days=3)


def level_for(label: str, status: str) -> str:
    if status != "ok":
        return "retake"
    return SEVERITY_TO_LEVEL.get(get_info(label)["severity"], "watch")


def level_text(level: str, lang: str) -> tuple[str, str]:
    """(short name, what to do) in the requested language."""
    _, _, _, en, ur, todo_en, todo_ur = LEVELS[level]
    return (ur, todo_ur) if lang == "ur" else (en, todo_en)


def default_reminder(level: str, now: datetime | None = None) -> datetime | None:
    days = REMIND_DAYS.get(level)
    return (now or datetime.now()).replace(microsecond=0) + timedelta(days=days) if days else None


# ---------------------------------------------------------------- how sure is the AI
SURENESS = {  # key: (bars out of 3, English, Urdu)
    "very": (3, "Very sure", "بہت یقینی"),
    "fairly": (2, "Fairly sure", "کچھ یقینی"),
    "not": (1, "Not sure", "یقینی نہیں"),
}
VERY_SURE = 0.90


def sureness(confidence: float, status: str) -> str:
    if status != "ok":
        return "not"
    return "very" if confidence >= VERY_SURE else "fairly"


def sureness_text(key: str, lang: str) -> str:
    return SURENESS[key][2 if lang == "ur" else 1]


# ---------------------------------------------------------------- names
def scan_title(label: str, status: str, lang: str) -> str:
    if status == "not_leaf":
        return "پتا نہیں" if lang == "ur" else "Not a leaf"
    info = get_info(label)
    if lang == "ur":
        return info["disease_ur"]
    name = info["disease_en"]
    crop_word = info["crop_en"].split()[0].lower()          # "Maize (Corn)" -> "maize"
    return name if crop_word in name.lower() else f"{info['crop_en']} · {name}"


def crop_name(label: str, lang: str) -> str:
    info = get_info(label)
    return info["crop_ur" if lang == "ur" else "crop_en"]


# ---------------------------------------------------------------- tasks & notifications
@dataclass(frozen=True)
class Task:
    kind: str            # "spray" | "recheck" | "retake"
    scan_id: int
    level: str
    title_en: str
    title_ur: str
    detail_en: str
    detail_ur: str
    due: datetime        # when it is (or was) due
    created: datetime    # when it became visible, used for "unread"

    def title(self, lang: str) -> str:
        return self.title_ur if lang == "ur" else self.title_en

    def detail(self, lang: str) -> str:
        return self.detail_ur if lang == "ur" else self.detail_en


def _due_text(due: datetime, now: datetime) -> tuple[str, str]:
    days = (due.date() - now.date()).days
    if days < 0:
        return f"overdue by {-days} day{'s' if days < -1 else ''}", f"{-days} دن تاخیر"
    if days == 0:
        return "due today", "آج"
    if days == 1:
        return "due tomorrow", "کل تک"
    return f"due in {days} days", f"{days} دن میں"


def tasks(scans: list[dict], now: datetime | None = None) -> list[Task]:
    """Open to-dos: reminders due within two days (or overdue) and unclear photos to retake."""
    now = now or datetime.now()
    out: list[Task] = []
    latest_ok_by_field: dict[str, int] = {}     # ids increase with time, and unlike timestamps never tie
    for s in scans:
        if s["status"] == "ok":
            latest_ok_by_field[s["field"]] = max(latest_ok_by_field.get(s["field"], 0), s["id"])

    for s in scans:
        if s["reminder_done"]:
            continue
        if s["status"] == "ok" and s["remind_at"] and s["remind_at"] - DUE_SOON <= now:
            info = get_info(s["label"])
            due_en, due_ur = _due_text(s["remind_at"], now)
            spray = s["level"] == "act"
            out.append(Task(
                kind="spray" if spray else "recheck", scan_id=s["id"], level=s["level"],
                title_en=f"{'Re-spray' if spray else 'Re-check'} {info['crop_en'].lower()} · {s['field']}",
                title_ur=f"{info['crop_ur']} {'پر دوبارہ اسپرے' if spray else 'دوبارہ چیک کریں'} · {s['field']}",
                detail_en=f"{info['disease_en']} · {due_en}", detail_ur=f"{info['disease_ur']} · {due_ur}",
                due=s["remind_at"], created=s["remind_at"] - DUE_SOON))
        elif s["status"] != "ok" and now - s["created_at"] <= RETAKE_WINDOW:
            if latest_ok_by_field.get(s["field"], 0) > s["id"]:
                continue   # a clear photo of this field was taken afterwards
            out.append(Task(
                kind="retake", scan_id=s["id"], level="retake",
                title_en=f"Retake photo · {s['field']}", title_ur=f"دوبارہ تصویر لیں · {s['field']}",
                detail_en="Last photo was not clear enough for the AI", detail_ur="پچھلی تصویر صاف نہیں تھی",
                due=s["created_at"], created=s["created_at"]))
    order = {"spray": 0, "retake": 1, "recheck": 2}
    return sorted(out, key=lambda t: (t.due, order[t.kind]))


@dataclass(frozen=True)
class Notification:
    level: str
    title_en: str
    title_ur: str
    detail_en: str
    detail_ur: str
    created: datetime
    scan_id: int | None = None
    kind: str = "summary"

    def title(self, lang: str) -> str:
        return self.title_ur if lang == "ur" else self.title_en

    def detail(self, lang: str) -> str:
        return self.detail_ur if lang == "ur" else self.detail_en


def notifications(scans: list[dict], seen_at: datetime | None, now: datetime | None = None) -> tuple[list[Notification], int]:
    """All notifications (newest first) and how many are unread."""
    now = now or datetime.now()
    items = [Notification(level=t.level, title_en=t.title_en, title_ur=t.title_ur, detail_en=t.detail_en,
                          detail_ur=t.detail_ur, created=t.created, scan_id=t.scan_id, kind=t.kind)
             for t in tasks(scans, now)]
    week = [s for s in scans if now - s["created_at"] <= timedelta(days=7)]
    if week:
        n_ok = sum(s["level"] == "ok" for s in week)
        n_act = sum(s["level"] in ("act", "watch") for s in week)
        items.append(Notification(
            level="summary", kind="summary",
            title_en="Weekly summary", title_ur="ہفتہ وار خلاصہ",
            detail_en=f"{len(week)} scans in the last 7 days · {n_ok} healthy · {n_act} need care",
            detail_ur=f"پچھلے ۷ دن میں {len(week)} معائنے · {n_ok} صحت مند · {n_act} کو علاج چاہیے",
            created=max(s["created_at"] for s in week)))
    items.sort(key=lambda n: n.created, reverse=True)
    unread = sum(1 for n in items if n.kind != "summary" and (seen_at is None or n.created > seen_at))
    return items, unread


# ---------------------------------------------------------------- dashboard numbers
def stats(scans: list[dict], now: datetime | None = None) -> dict:
    now = now or datetime.now()
    clear = [s for s in scans if s["status"] == "ok"]
    diseased = [s for s in clear if s["level"] != "ok"]
    return {
        "total": len(scans),
        "this_week": sum(now - s["created_at"] <= timedelta(days=7) for s in scans),
        "healthy": sum(s["level"] == "ok" for s in clear),
        "healthy_share": (sum(s["level"] == "ok" for s in clear) / len(clear)) if clear else None,
        "diseased": len(diseased),
        "distinct_diseases": len({s["label"] for s in diseased}),
        "follow_up": len([t for t in tasks(scans, now) if t.kind != "retake"]),
        "levels": Counter(s["level"] for s in scans),
    }


def daily_counts(scans: list[dict], days: int = 7, now: datetime | None = None) -> list[tuple[datetime, int]]:
    today = (now or datetime.now()).date()
    counts = Counter(s["created_at"].date() for s in scans)
    return [(today - timedelta(days=i), counts.get(today - timedelta(days=i), 0)) for i in range(days - 1, -1, -1)]


def trend(previous: dict | None, current: dict) -> str | None:
    """'better', 'worse' or 'same' compared with the last clear scan of the same field."""
    if not previous or current["status"] != "ok" or previous["level"] not in LEVEL_RANK:
        return None
    if get_info(previous["label"])["crop_en"] != get_info(current["label"])["crop_en"]:
        return None            # a different crop in the same field is not a before/after comparison
    a, b = LEVEL_RANK[previous["level"]], LEVEL_RANK[current["level"]]
    return "better" if b < a else "worse" if b > a else "same"
