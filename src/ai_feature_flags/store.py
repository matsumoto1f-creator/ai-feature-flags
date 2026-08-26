"""Persistence: flags, quality events, rollout history.

SQLite, same reasoning as the sibling projects. Flag config is small and read through
the SDK's TTL cache, so the read path never touches the database on the hot path.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from ai_feature_flags.models import Flag, QualityEvent, RolloutEvent

DEFAULT_DB = "flags.db"

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS flags (
    name    TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quality_events (
    id         TEXT PRIMARY KEY,
    flag_name  TEXT NOT NULL,
    unit_id    TEXT NOT NULL,
    variant    TEXT NOT NULL,
    at         TEXT NOT NULL,
    score      REAL NOT NULL,
    passed     INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    errored    INTEGER NOT NULL,
    shadow     INTEGER NOT NULL DEFAULT 0,
    note       TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_quality ON quality_events(flag_name, variant, at DESC);

CREATE TABLE IF NOT EXISTS rollout_events (
    at         TEXT NOT NULL,
    flag_name  TEXT NOT NULL,
    action     TEXT NOT NULL,
    from_stage INTEGER NOT NULL,
    to_stage   INTEGER NOT NULL,
    actor      TEXT NOT NULL,
    reason     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rollout ON rollout_events(flag_name, at DESC);
"""


class FlagStore:
    def __init__(self, path: str | Path = DEFAULT_DB) -> None:
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def __enter__(self) -> "FlagStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self._conn.close()

    def save_flag(self, flag: Flag) -> None:
        with self._conn:
            self._conn.execute("INSERT OR REPLACE INTO flags VALUES (?,?)",
                               (flag.name, flag.model_dump_json()))

    def get_flag(self, name: str) -> Flag | None:
        row = self._conn.execute("SELECT payload FROM flags WHERE name = ?", (name,)).fetchone()
        return Flag.model_validate_json(row["payload"]) if row else None

    def list_flags(self) -> list[Flag]:
        return [Flag.model_validate_json(r["payload"])
                for r in self._conn.execute("SELECT payload FROM flags ORDER BY name")]

    def record_quality(self, event: QualityEvent) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO quality_events VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (event.id, event.flag_name, event.unit_id, event.variant, event.at.isoformat(),
                 event.score, int(event.passed), event.latency_ms, int(event.errored),
                 int(event.shadow), event.note),
            )

    def quality_events(self, flag_name: str, variant: str | None = None,
                       limit: int = 1000) -> list[QualityEvent]:
        sql = "SELECT * FROM quality_events WHERE flag_name = ?"
        params: list = [flag_name]
        if variant:
            sql += " AND variant = ?"
            params.append(variant)
        sql += " ORDER BY at DESC LIMIT ?"
        params.append(limit)
        return [
            QualityEvent(
                id=r["id"], flag_name=r["flag_name"], unit_id=r["unit_id"], variant=r["variant"],
                at=datetime.fromisoformat(r["at"]), score=r["score"], passed=bool(r["passed"]),
                latency_ms=r["latency_ms"], errored=bool(r["errored"]),
                shadow=bool(r["shadow"]), note=r["note"],
            )
            for r in self._conn.execute(sql, params)
        ]

    def record_rollout(self, event: RolloutEvent) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO rollout_events VALUES (?,?,?,?,?,?,?)",
                (event.at.isoformat(), event.flag_name, event.action, event.from_stage,
                 event.to_stage, event.actor, event.reason),
            )

    def rollout_history(self, flag_name: str | None = None, limit: int = 50) -> list[dict]:
        sql = "SELECT * FROM rollout_events"
        params: list = []
        if flag_name:
            sql += " WHERE flag_name = ?"
            params.append(flag_name)
        sql += " ORDER BY at DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self._conn.execute(sql, params)]
