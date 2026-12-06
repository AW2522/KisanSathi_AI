"""Tests for accounts/scans storage (utils.db) and farmer logic (utils.farm)."""

from datetime import datetime, timedelta

import pytest
from PIL import Image

from utils import db, farm

HEALTHY = "Tomato___healthy"            # severity None  -> ok
WATCH = "Corn_(maize)___Common_rust_"   # severity Medium -> watch
CRITICAL = "Tomato___Late_blight"       # severity Critical -> act


@pytest.fixture
def dbp(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def user(dbp):
    return db.create_user("0300 1234567", "1234", "Ali", "farmer", db=dbp)


# ---------------------------------------------------------------- accounts
@pytest.mark.parametrize("raw", ["03001234567", "+92 300 1234567", "923001234567", "3001234567", "0092-300-1234567"])
def test_phone_formats_normalise(raw):
    assert db.normalize_phone(raw) == "923001234567"


@pytest.mark.parametrize("raw", ["", "12345", "04001234567", "0300123456", "abc"])
def test_bad_phone_rejected(raw):
    with pytest.raises(db.AuthError, match="invalid_phone"):
        db.normalize_phone(raw)


@pytest.mark.parametrize("pin", ["", "123", "12345", "12a4"])
def test_bad_pin_rejected(dbp, pin):
    with pytest.raises(db.AuthError, match="invalid_pin"):
        db.create_user("03001234567", pin, "Ali", db=dbp)


def test_pin_is_hashed_and_login_works(dbp, user):
    with db.connect(dbp) as con:
        row = con.execute("SELECT pin_hash, salt FROM users").fetchone()
    assert b"1234" not in row["pin_hash"] and len(row["salt"]) == 16
    assert db.authenticate("+923001234567", "1234", db=dbp)["id"] == user["id"]
    with pytest.raises(db.AuthError, match="wrong_credentials"):
        db.authenticate("03001234567", "9999", db=dbp)
    with pytest.raises(db.AuthError, match="wrong_credentials"):
        db.authenticate("03111111111", "1234", db=dbp)


def test_duplicate_phone(dbp, user):
    with pytest.raises(db.AuthError, match="phone_taken"):
        db.create_user("03001234567", "5555", "Other", db=dbp)


def test_lockout_after_repeated_failures(dbp, user):
    for _ in range(db.MAX_FAILED - 1):
        with pytest.raises(db.AuthError, match="wrong_credentials"):
            db.authenticate("03001234567", "0000", db=dbp)
    with pytest.raises(db.AuthError, match="locked"):
        db.authenticate("03001234567", "0000", db=dbp)
    with pytest.raises(db.AuthError, match="locked"):     # even the right PIN is refused while locked
        db.authenticate("03001234567", "1234", db=dbp)


def test_change_pin(dbp, user):
    with pytest.raises(db.AuthError):
        db.change_pin(user["id"], "0000", "4321", db=dbp)
    db.change_pin(user["id"], "1234", "4321", db=dbp)
    assert db.authenticate("03001234567", "4321", db=dbp)


def test_guest_cannot_sign_in(dbp):
    guest = db.create_guest(db=dbp)
    assert guest["phone"].startswith("guest-") and guest["role"] == "expert"


# ---------------------------------------------------------------- scans
def _add(dbp, uid, label, field="Field 1", status="ok", conf=0.95, when=None, remind=True):
    level = farm.level_for(label, status)
    sid = db.add_scan(uid, image_hash="h", field=field, label=label, confidence=conf, status=status, level=level,
                      thumb=db.make_thumbnail(Image.new("RGB", (600, 400), "green")),
                      remind_at=farm.default_reminder(level) if remind and status == "ok" else None, db=dbp)
    if when:
        with db.connect(dbp) as con:
            con.execute("UPDATE scans SET created_at = ? WHERE id = ?", (when.isoformat(timespec="seconds"), sid))
    return sid


def test_scans_are_private_per_user(dbp, user):
    other = db.create_user("03119876543", "1111", "Sara", db=dbp)
    sid = _add(dbp, user["id"], CRITICAL)
    assert db.list_scans(other["id"], db=dbp) == []
    assert db.get_scan(other["id"], sid, db=dbp) is None
    db.delete_scan(other["id"], sid, db=dbp)                 # cannot delete someone else's scan
    assert len(db.list_scans(user["id"], db=dbp)) == 1
    thumb = Image.open(__import__("io").BytesIO(db.list_scans(user["id"], db=dbp)[0]["thumb"]))
    assert max(thumb.size) <= db.THUMB_SIZE


def test_feedback_and_cascade_delete(dbp, user):
    sid = _add(dbp, user["id"], HEALTHY)
    db.set_feedback(user["id"], sid, "no", db=dbp)
    assert db.get_scan(user["id"], sid, db=dbp)["feedback"] == "no"
    with pytest.raises(ValueError):
        db.set_feedback(user["id"], sid, "maybe", db=dbp)
    db.delete_user(user["id"], db=dbp)
    with db.connect(dbp) as con:
        assert con.execute("SELECT COUNT(*) FROM scans").fetchone()[0] == 0


# ---------------------------------------------------------------- farm logic
def test_levels_and_sureness():
    assert farm.level_for(HEALTHY, "ok") == "ok"
    assert farm.level_for(WATCH, "ok") == "watch"
    assert farm.level_for(CRITICAL, "ok") == "act"
    assert farm.level_for(CRITICAL, "uncertain") == "retake"
    assert farm.sureness(0.95, "ok") == "very"
    assert farm.sureness(0.70, "ok") == "fairly"
    assert farm.sureness(0.95, "uncertain") == "not"
    assert farm.default_reminder("ok") is None


def test_tasks_follow_reminders_and_retakes(dbp, user):
    now = datetime.now()
    _add(dbp, user["id"], CRITICAL, field="A", when=now - timedelta(days=6))   # reminder set at insert time (+7d)
    with db.connect(dbp) as con:   # pretend the reminder is due tomorrow
        con.execute("UPDATE scans SET remind_at = ?", ((now + timedelta(days=1)).isoformat(timespec="seconds"),))
    _add(dbp, user["id"], HEALTHY, field="B")                                      # no reminder
    retake_id = _add(dbp, user["id"], CRITICAL, field="C", status="uncertain", conf=0.4)
    scans = db.list_scans(user["id"], db=dbp)
    kinds = sorted(t.kind for t in farm.tasks(scans, now))
    assert kinds == ["retake", "spray"]

    _add(dbp, user["id"], HEALTHY, field="C")                                      # a clear photo of field C resolves the retake
    assert [t.kind for t in farm.tasks(db.list_scans(user["id"], db=dbp), now)] == ["spray"]

    db.complete_reminder(user["id"], db.list_scans(user["id"], db=dbp)[-1]["id"], db=dbp)
    assert farm.tasks(db.list_scans(user["id"], db=dbp), now) == []
    assert retake_id


def test_notifications_unread_count(dbp, user):
    _add(dbp, user["id"], CRITICAL, status="uncertain", conf=0.3)
    scans = db.list_scans(user["id"], db=dbp)
    items, unread = farm.notifications(scans, seen_at=None)
    assert unread == 1 and {n.kind for n in items} == {"retake", "summary"}
    _, unread = farm.notifications(scans, seen_at=datetime.now() + timedelta(seconds=1))
    assert unread == 0


def test_stats_and_trend(dbp, user):
    _add(dbp, user["id"], "Tomato___Early_blight", field="A")          # watch -> act on the same tomato field
    _add(dbp, user["id"], CRITICAL, field="A")
    _add(dbp, user["id"], HEALTHY, field="B")
    scans = db.list_scans(user["id"], db=dbp)
    s = farm.stats(scans)
    assert (s["total"], s["healthy"], s["diseased"], s["distinct_diseases"]) == (3, 1, 2, 2)
    latest_a = next(x for x in scans if x["field"] == "A")
    prev = db.previous_scan(user["id"], "A", latest_a["id"], db=dbp)
    assert farm.trend(prev, latest_a) == "worse"
    assert sum(n for _, n in farm.daily_counts(scans)) == 3
    healthy_b = next(x for x in scans if x["field"] == "B")
    other_crop = {**healthy_b, "label": "Apple___healthy"}
    assert farm.trend(healthy_b, other_crop) is None        # different crops are not compared
