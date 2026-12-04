"""Saved reports in SQLite (CLAUDE.md §12, "My reports").

One table, ``reports``, one row per submitted report. The uploaded photo or video is copied to
``data/uploads/`` and the row keeps its path. Lists (labels, reasons) are stored as JSON text.
SQLite is a single file and needs no server, so the app works offline.

    db = default_db_path()
    init_db(db)
    report_id = save_report(db, {...})
    rows = list_reports(db)
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from civiclens.config import load_config

STATUSES = ["submitted", "in_progress", "resolved", "rejected"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at              TEXT NOT NULL,
    media_type              TEXT NOT NULL,          -- photo | video
    media_path              TEXT,                   -- relative to data_root
    labels                  TEXT NOT NULL,          -- JSON list, e.g. ["damaged"]
    confidence              TEXT,                   -- JSON {label: probability}
    damage_level            TEXT,                   -- minor | severe (estimated) | NULL
    severity_level          TEXT,                   -- None | Low | Medium | High | Critical
    severity_score          REAL,
    severity_reasons        TEXT,                   -- JSON list of strings
    latitude                REAL,
    longitude               REAL,
    address                 TEXT,
    location_source         TEXT,                   -- exif | manual | NULL
    road_type               TEXT,
    near_school_or_hospital INTEGER,
    duration                TEXT,
    description             TEXT,
    complaint               TEXT,
    language                TEXT,
    complaint_source        TEXT,                   -- template | anthropic | ...
    model_checkpoint        TEXT,
    status                  TEXT NOT NULL DEFAULT 'submitted'
);
"""

COLUMNS = ["created_at", "media_type", "media_path", "labels", "confidence", "damage_level", "severity_level",
           "severity_score", "severity_reasons", "latitude", "longitude", "address", "location_source",
           "road_type", "near_school_or_hospital", "duration", "description", "complaint", "language",
           "complaint_source", "model_checkpoint", "status"]
JSON_COLUMNS = {"labels", "confidence", "severity_reasons"}


def default_db_path(cfg: dict[str, Any] | None = None) -> Path:
    """``data_root / storage.db`` from config."""
    cfg = cfg or load_config()
    return Path(cfg["resolved"]["data_root"]) / cfg["storage"]["db"]


def _connect(db_path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    return con


def init_db(db_path: str | Path) -> None:
    """Create the database file and table if they don't exist (safe to call every time)."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(db_path)) as con, con:
        con.executescript(SCHEMA)


def save_media(data: bytes, suffix: str, cfg: dict[str, Any] | None = None) -> str:
    """Store an uploaded file under ``data/uploads/`` with a random name; return the path relative to data_root."""
    cfg = cfg or load_config()
    root = Path(cfg["resolved"]["data_root"])
    rel = Path(cfg["storage"]["uploads_dir"]) / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}{suffix.lower()}"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(data)
    return rel.as_posix()


def save_report(db_path: str | Path, report: dict[str, Any]) -> int:
    """Insert one report and return its id. Unknown keys are ignored; missing ones are stored as NULL."""
    init_db(db_path)
    row = {k: report.get(k) for k in COLUMNS}
    row["created_at"] = row["created_at"] or datetime.now().isoformat(timespec="seconds")
    row["status"] = row["status"] or "submitted"
    if row["status"] not in STATUSES:
        raise ValueError(f"Unknown status {row['status']!r}; use one of {STATUSES}")
    if not row["media_type"]:
        raise ValueError("media_type is required (photo or video)")
    row["labels"] = row["labels"] or []
    if row["near_school_or_hospital"] is not None:
        row["near_school_or_hospital"] = int(bool(row["near_school_or_hospital"]))
    for k in JSON_COLUMNS:
        if row[k] is not None:
            row[k] = json.dumps(row[k], ensure_ascii=False)
    cols = ", ".join(COLUMNS)
    marks = ", ".join("?" for _ in COLUMNS)
    with closing(_connect(db_path)) as con, con:
        cur = con.execute(f"INSERT INTO reports ({cols}) VALUES ({marks})", [row[k] for k in COLUMNS])
        return int(cur.lastrowid)


def _to_dict(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    for k in JSON_COLUMNS:
        if d.get(k):
            d[k] = json.loads(d[k])
    if d.get("near_school_or_hospital") is not None:
        d["near_school_or_hospital"] = bool(d["near_school_or_hospital"])
    return d


def list_reports(db_path: str | Path, limit: int = 200) -> list[dict[str, Any]]:
    """Newest first."""
    if not Path(db_path).exists():
        return []
    with closing(_connect(db_path)) as con:
        rows = con.execute("SELECT * FROM reports ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [_to_dict(r) for r in rows]


def get_report(db_path: str | Path, report_id: int) -> dict[str, Any] | None:
    """One report by id, or ``None``."""
    if not Path(db_path).exists():
        return None
    with closing(_connect(db_path)) as con:
        r = con.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    return _to_dict(r) if r else None


def update_status(db_path: str | Path, report_id: int, status: str) -> None:
    """Change a report's status (submitted / in_progress / resolved / rejected)."""
    if status not in STATUSES:
        raise ValueError(f"Unknown status {status!r}; use one of {STATUSES}")
    with closing(_connect(db_path)) as con, con:
        con.execute("UPDATE reports SET status = ? WHERE id = ?", (status, report_id))
