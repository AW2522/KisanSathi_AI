"""
Local SQLite storage for user accounts and saved scans.

* PINs are never stored: only a salted scrypt hash (``hashlib.scrypt``) is kept.
* After ``MAX_FAILED`` wrong PINs an account is locked for ``LOCK_MINUTES``.
* Every query is parameterised; every scan query is scoped to the signed-in user.

All functions take plain values and return plain dicts, so this module can be swapped
for a hosted database (e.g. Supabase/Postgres) without touching the pages.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image

DB_PATH = Path(os.environ.get("KISANSATHI_DB", Path(__file__).resolve().parent.parent / "data" / "kisansathi.db"))
ROLES = ("farmer", "expert")
MAX_FAILED = 5
LOCK_MINUTES = 5
THUMB_SIZE = 256
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    phone            TEXT NOT NULL UNIQUE,
    name             TEXT NOT NULL,
    role             TEXT NOT NULL CHECK (role IN ('farmer', 'expert')),
    pin_hash         BLOB NOT NULL,
    salt             BLOB NOT NULL,
    lang             TEXT NOT NULL DEFAULT 'en',
    failed_attempts  INTEGER NOT NULL DEFAULT 0,
    locked_until     TEXT,
    notif_seen_at    TEXT,
    created_at       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scans (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at     TEXT NOT NULL,
    image_hash     TEXT NOT NULL,
    field          TEXT NOT NULL,
    label          TEXT NOT NULL,
    confidence     REAL NOT NULL,
    status         TEXT NOT NULL,
    level          TEXT NOT NULL,
    thumb          BLOB,
    feedback       TEXT,
    remind_at      TEXT,
    reminder_done  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_scans_user_time ON scans(user_id, created_at);
"""


class AuthError(ValueError):
    """Wrong credentials, invalid input or a locked account. The message is safe to show to the user."""


# ---------------------------------------------------------------- connection
@contextmanager
def connect(path: Path | None = None):
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def _now() -> datetime:
    return datetime.now().replace(microsecond=0)


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat(timespec="seconds") if dt else None


# ---------------------------------------------------------------- validation & hashing
def normalize_phone(raw: str) -> str:
    """Accepts 03XXXXXXXXX, 3XXXXXXXXX, +923XXXXXXXXX or 923XXXXXXXXX; returns 923XXXXXXXXX."""
    digits = re.sub(r"\D", "", raw or "")
    if digits.startswith("0092"):
        digits = digits[2:]
    if digits.startswith("92") and len(digits) == 12:
        digits = digits[2:]
    elif digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]
    if not re.fullmatch(r"3\d{9}", digits):
        raise AuthError("invalid_phone")
    return "92" + digits


def validate_pin(pin: str) -> str:
    if not re.fullmatch(r"\d{4}", pin or ""):
        raise AuthError("invalid_pin")
    return pin


def _hash_pin(pin: str, salt: bytes) -> bytes:
    return hashlib.scrypt(pin.encode(), salt=salt, **_SCRYPT)


def _public(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    return {k: row[k] for k in ("id", "phone", "name", "role", "lang", "notif_seen_at", "created_at")}


# ---------------------------------------------------------------- users
def create_user(phone: str, pin: str, name: str, role: str = "farmer", lang: str = "en", *, db: Path | None = None) -> dict:
    phone = normalize_phone(phone)
    validate_pin(pin)
    name = (name or "").strip()
    if not 1 <= len(name) <= 60:
        raise AuthError("invalid_name")
    if role not in ROLES:
        raise AuthError("invalid_role")
    salt = os.urandom(16)
    with connect(db) as con:
        try:
            cur = con.execute(
                "INSERT INTO users (phone, name, role, pin_hash, salt, lang, created_at) VALUES (?,?,?,?,?,?,?)",
                (phone, name, role, _hash_pin(pin, salt), salt, lang, _iso(_now())))
        except sqlite3.IntegrityError:
            raise AuthError("phone_taken") from None
        return _public(con.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone())


def authenticate(phone: str, pin: str, *, db: Path | None = None) -> dict:
    phone = normalize_phone(phone)
    validate_pin(pin)
    with connect(db) as con:
        row = con.execute("SELECT * FROM users WHERE phone = ?", (phone,)).fetchone()
        if row is None:
            _hash_pin(pin, b"0" * 16)          # same work as a real check: no timing hint that the number is unknown
            raise AuthError("wrong_credentials")
        if row["locked_until"] and datetime.fromisoformat(row["locked_until"]) > _now():
            raise AuthError("locked")
        if not hmac.compare_digest(_hash_pin(pin, row["salt"]), row["pin_hash"]):
            failed = row["failed_attempts"] + 1
            locked = _iso(_now() + timedelta(minutes=LOCK_MINUTES)) if failed >= MAX_FAILED else None
            con.execute("UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                        (0 if locked else failed, locked, row["id"]))
            con.commit()   # keep the counter: the exception below would otherwise roll it back
            raise AuthError("locked" if locked else "wrong_credentials")
        con.execute("UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?", (row["id"],))
        return _public(row)


def get_user(user_id: int, *, db: Path | None = None) -> dict | None:
    with connect(db) as con:
        return _public(con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())


def update_user(user_id: int, *, name: str | None = None, lang: str | None = None, role: str | None = None,
                db: Path | None = None) -> dict:
    sets, args = [], []
    if name is not None:
        name = name.strip()
        if not 1 <= len(name) <= 60:
            raise AuthError("invalid_name")
        sets.append("name = ?")
        args.append(name)
    if lang is not None:
        sets.append("lang = ?")
        args.append("ur" if lang == "ur" else "en")
    if role is not None:
        if role not in ROLES:
            raise AuthError("invalid_role")
        sets.append("role = ?")
        args.append(role)
    with connect(db) as con:
        if sets:
            con.execute(f"UPDATE users SET {', '.join(sets)} WHERE id = ?", (*args, user_id))
        return _public(con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())


def change_pin(user_id: int, old_pin: str, new_pin: str, *, db: Path | None = None) -> None:
    validate_pin(new_pin)
    with connect(db) as con:
        row = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None or not hmac.compare_digest(_hash_pin(validate_pin(old_pin), row["salt"]), row["pin_hash"]):
            raise AuthError("wrong_credentials")
        salt = os.urandom(16)
        con.execute("UPDATE users SET pin_hash = ?, salt = ? WHERE id = ?", (_hash_pin(new_pin, salt), salt, user_id))


def mark_notifications_seen(user_id: int, *, db: Path | None = None) -> None:
    with connect(db) as con:
        con.execute("UPDATE users SET notif_seen_at = ? WHERE id = ?", (_iso(_now()), user_id))


def delete_user(user_id: int, *, db: Path | None = None) -> None:
    with connect(db) as con:
        con.execute("DELETE FROM users WHERE id = ?", (user_id,))   # scans go with it (ON DELETE CASCADE)


# ---------------------------------------------------------------- scans
def make_thumbnail(img: Image.Image, size: int = THUMB_SIZE) -> bytes:
    thumb = img.convert("RGB").copy()
    thumb.thumbnail((size, size))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def add_scan(user_id: int, *, image_hash: str, field: str, label: str, confidence: float, status: str, level: str,
             thumb: bytes | None = None, remind_at: datetime | None = None, db: Path | None = None) -> int:
    field = (field or "").strip()[:40] or "Field 1"
    with connect(db) as con:
        cur = con.execute(
            "INSERT INTO scans (user_id, created_at, image_hash, field, label, confidence, status, level, thumb, remind_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (user_id, _iso(_now()), image_hash, field, label, float(confidence), status, level, thumb, _iso(remind_at)))
        return cur.lastrowid


def _scan(row: sqlite3.Row) -> dict:
    d = dict(row)
    for key in ("created_at", "remind_at"):
        d[key] = datetime.fromisoformat(d[key]) if d[key] else None
    return d


def list_scans(user_id: int, *, limit: int | None = None, since: datetime | None = None,
               db: Path | None = None) -> list[dict]:
    q, args = "SELECT * FROM scans WHERE user_id = ?", [user_id]
    if since:
        q += " AND created_at >= ?"
        args.append(_iso(since))
    q += " ORDER BY created_at DESC, id DESC"
    if limit:
        q += " LIMIT ?"
        args.append(int(limit))
    with connect(db) as con:
        return [_scan(r) for r in con.execute(q, args).fetchall()]


def get_scan(user_id: int, scan_id: int, *, db: Path | None = None) -> dict | None:
    with connect(db) as con:
        row = con.execute("SELECT * FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id)).fetchone()
        return _scan(row) if row else None


def previous_scan(user_id: int, field: str, before_id: int, *, db: Path | None = None) -> dict | None:
    """Most recent earlier scan of the same field (used for before/after tracking)."""
    with connect(db) as con:
        row = con.execute("SELECT * FROM scans WHERE user_id = ? AND field = ? AND id < ? AND status = 'ok'"
                          " ORDER BY id DESC LIMIT 1", (user_id, field, before_id)).fetchone()
        return _scan(row) if row else None


def fields(user_id: int, *, db: Path | None = None) -> list[str]:
    with connect(db) as con:
        rows = con.execute("SELECT field, MAX(id) AS last FROM scans WHERE user_id = ? GROUP BY field ORDER BY last DESC",
                           (user_id,)).fetchall()
        return [r["field"] for r in rows]


def set_feedback(user_id: int, scan_id: int, feedback: str | None, *, db: Path | None = None) -> None:
    if feedback not in (None, "yes", "no", "unsure"):
        raise ValueError("feedback must be yes, no, unsure or None")
    with connect(db) as con:
        con.execute("UPDATE scans SET feedback = ? WHERE id = ? AND user_id = ?", (feedback, scan_id, user_id))


def set_reminder(user_id: int, scan_id: int, remind_at: datetime | None, *, db: Path | None = None) -> None:
    with connect(db) as con:
        con.execute("UPDATE scans SET remind_at = ?, reminder_done = 0 WHERE id = ? AND user_id = ?",
                    (_iso(remind_at), scan_id, user_id))


def complete_reminder(user_id: int, scan_id: int, *, db: Path | None = None) -> None:
    with connect(db) as con:
        con.execute("UPDATE scans SET reminder_done = 1 WHERE id = ? AND user_id = ?", (scan_id, user_id))


def delete_scan(user_id: int, scan_id: int, *, db: Path | None = None) -> None:
    with connect(db) as con:
        con.execute("DELETE FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id))


def create_guest(lang: str = "en", role: str = "expert", *, db: Path | None = None) -> dict:
    """A throw-away demo account. Its PIN is random and never shown, so nobody can sign back into it."""
    salt = os.urandom(16)
    with connect(db) as con:
        cur = con.execute(
            "INSERT INTO users (phone, name, role, pin_hash, salt, lang, created_at) VALUES (?,?,?,?,?,?,?)",
            (f"guest-{os.urandom(6).hex()}", "Guest", role, _hash_pin(os.urandom(8).hex(), salt), salt,
             "ur" if lang == "ur" else "en", _iso(_now())))
        return _public(con.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone())
